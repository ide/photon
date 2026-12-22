import AVFoundation
import CoreMotion
import Foundation
import simd

struct IMUSample: Sendable {
    let timestamp: TimeInterval // mach uptime seconds (same clock family as CMSampleBuffer PTS)
    let rotationRate: SIMD3<Float> // rad/s
    let userAcceleration: SIMD3<Float> // g
    let gravity: SIMD3<Float>
    let omegaMagnitude: Float // rad/s
}

struct TremorSnapshot: Sendable {
    let omegaRadPerSec: Float
    let predictedBlurPixels: Float
    let isTripodStill: Bool
    let isZeroVelocitySweetSpot: Bool
    let history: [Float] // last ~48 samples for live tremor oscilloscope
}

struct PhotometricMeter: Sendable {
    let ev100: Double
    let estimatedLux: Double
    let exposureSeconds: Double
    let iso: Float
}

/// 100 Hz CoreMotion IMU hub powering zero-velocity shutter gating, 3D gyro parallax tilt,
/// and photometric scene lux telemetry.
final class SensorPhysicsHub: @unchecked Sendable {
    static let shared = SensorPhysicsHub()

    private let motionManager = CMMotionManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "swift.ide.DuoPhoton.imu100hz"
        q.qualityOfService = .userInteractive
        q.maxConcurrentOperationCount = 1
        return q
    }()

    private let lock = NSLock()
    private var ring: [IMUSample] = []
    private let maxSamples = 400 // 4 seconds at 100 Hz
    private var isRunning = false
    private var lastExposureSeconds: Double = 1.0 / 60.0
    private var focalPixels: Float = 3127.0

    var onTremorUpdate: (@Sendable (TremorSnapshot) -> Void)?
    private var lastPublishTime: TimeInterval = 0

    private init() {}

    func start() {
        lock.lock()
        if isRunning {
            lock.unlock()
            return
        }
        isRunning = true
        lock.unlock()

        guard motionManager.isDeviceMotionAvailable else { return }
        motionManager.deviceMotionUpdateInterval = 0.01 // 100 Hz
        motionManager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] dm, _ in
            guard let self, let dm else { return }
            let rot = SIMD3<Float>(
                Float(dm.rotationRate.x),
                Float(dm.rotationRate.y),
                Float(dm.rotationRate.z)
            )
            let acc = SIMD3<Float>(
                Float(dm.userAcceleration.x),
                Float(dm.userAcceleration.y),
                Float(dm.userAcceleration.z)
            )
            let grav = SIMD3<Float>(
                Float(dm.gravity.x),
                Float(dm.gravity.y),
                Float(dm.gravity.z)
            )
            let mag = simd_length(rot)
            let sample = IMUSample(
                timestamp: dm.timestamp,
                rotationRate: rot,
                userAcceleration: acc,
                gravity: grav,
                omegaMagnitude: mag
            )

            var shouldPublish = false
            var snapshot: TremorSnapshot?

            self.lock.lock()
            self.ring.append(sample)
            if self.ring.count > self.maxSamples {
                self.ring.removeFirst(self.ring.count - self.maxSamples)
            }
            let expSec = self.lastExposureSeconds
            let fPx = self.focalPixels
            if dm.timestamp - self.lastPublishTime >= 0.05 { // 20 Hz UI oscilloscope
                self.lastPublishTime = dm.timestamp
                shouldPublish = true
                let tail = self.ring.suffix(48).map(\.omegaMagnitude)
                let blur = fPx * mag * Float(expSec)
                snapshot = TremorSnapshot(
                    omegaRadPerSec: mag,
                    predictedBlurPixels: blur,
                    isTripodStill: mag < 0.009,
                    isZeroVelocitySweetSpot: mag < 0.055,
                    history: tail
                )
            }
            self.lock.unlock()

            if shouldPublish, let snap = snapshot {
                self.onTremorUpdate?(snap)
            }
        }
    }

    func stop() {
        lock.lock()
        isRunning = false
        lock.unlock()
        motionManager.stopDeviceMotionUpdates()
    }

    func updateCameraOptics(exposureSeconds: Double, focalLengthPixels: Float = 3127.0) {
        lock.lock()
        lastExposureSeconds = max(1e-6, exposureSeconds)
        focalPixels = focalLengthPixels
        lock.unlock()
    }

    func latestSample() -> IMUSample? {
        lock.lock()
        defer { lock.unlock() }
        return ring.last
    }

    /// Waits up to `maxWaitMS` for the physiological 8-12 Hz hand-tremor angular velocity to pass through a
    /// local turnaround minimum (zero-velocity sweet spot), returning the omega magnitude at release!
    func waitForZeroVelocityShutter(
        maxWaitMS: Int = 650,
        thresholdRadPerSec: Float = 0.052
    ) async -> (omegaAtRelease: Float, waitedMS: Double, hitMinimum: Bool) {
        start()
        let t0 = CFAbsoluteTimeGetCurrent()
        let deadline = t0 + Double(maxWaitMS) / 1000.0
        var prevOmega: Float = latestSample()?.omegaMagnitude ?? 0.0
        var wasFalling = false
        var bestSeen: Float = prevOmega

        // If already tripod-locked or ultra-steady, fire immediately!
        if prevOmega < 0.018 {
            return (prevOmega, 0, true)
        }

        while CFAbsoluteTimeGetCurrent() < deadline {
            try? await Task.sleep(for: .milliseconds(10))
            let cur = latestSample()?.omegaMagnitude ?? prevOmega
            bestSeen = min(bestSeen, cur)

            if cur <= thresholdRadPerSec {
                let waited = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                return (cur, waited, true)
            }
            // Local turnaround detection: omega was dropping and just inflected upward at a low valley
            if cur < prevOmega - 0.002 {
                wasFalling = true
            } else if wasFalling && cur > prevOmega + 0.003 && prevOmega < thresholdRadPerSec * 2.2 {
                let waited = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                return (prevOmega, waited, true)
            }
            prevOmega = cur
        }
        let waited = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (latestSample()?.omegaMagnitude ?? bestSeen, waited, false)
    }

    /// Computes calibrated photometric EV100 and approximate illuminance (lux) from physical exposure electronics.
    static func computePhotometricMeter(aperture: Float, exposureSeconds: Double, iso: Float) -> PhotometricMeter {
        let n = max(1.0, Double(aperture))
        let t = max(1e-6, exposureSeconds)
        let isoVal = max(1.0, Double(iso))
        let ev100 = log2((n * n) / t) - log2(isoVal / 100.0)
        // ISO 2720 incident calibration constant (2.5 * 2^EV100 lux)
        let lux = 2.5 * pow(2.0, ev100)
        return PhotometricMeter(ev100: ev100, estimatedLux: lux, exposureSeconds: t, iso: iso)
    }

    /// Crash-proof wrapper around `AVCaptureDevice.temperatureAndTintValues(for:)`:
    /// clamps raw `deviceWhiteBalanceGains` strictly into `[1.0, maxWhiteBalanceGain]` so Frame-1 / MultiCam
    /// transient zero/out-of-range gains NEVER throw `NSInvalidArgumentException`!
    static func safeTemperatureAndTint(for device: AVCaptureDevice) -> (temperature: Float, tint: Float) {
        let maxG = device.maxWhiteBalanceGain
        guard maxG.isFinite, maxG >= 1.0 else { return (5200.0, 0.0) }
        let raw = device.deviceWhiteBalanceGains
        guard raw.redGain.isFinite, raw.greenGain.isFinite, raw.blueGain.isFinite,
              raw.redGain > 0.01, raw.greenGain > 0.01, raw.blueGain > 0.01 else {
            return (5200.0, 0.0)
        }
        let clamped = AVCaptureDevice.WhiteBalanceGains(
            redGain: min(maxG, max(1.0, raw.redGain)),
            greenGain: min(maxG, max(1.0, raw.greenGain)),
            blueGain: min(maxG, max(1.0, raw.blueGain))
        )
        let tt = device.temperatureAndTintValues(for: clamped)
        let k = tt.temperature.isFinite ? max(2000.0, min(10000.0, tt.temperature)) : 5200.0
        let t = tt.tint.isFinite ? max(-150.0, min(150.0, tt.tint)) : 0.0
        return (k, t)
    }
}
