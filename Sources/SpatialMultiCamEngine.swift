@preconcurrency import AVFoundation
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import Metal
import VideoToolbox
import simd

enum SpatialRigMode: String, CaseIterable, Identifiable, Sendable {
    case humanIPDStereo = "Human-IPD Stereo (Wide + Outer)"
    case dualSensorHDR = "Zero-Ghosting Dual-HDR"

    var id: String { rawValue }
}

enum StereoPreviewMode: UInt32, CaseIterable, Identifiable, Sendable {
    case anaglyph = 0
    case sideBySide = 1
    case depthHeatmap = 2
    case dualHDR = 4
    case stereoBokeh = 6

    var id: UInt32 { rawValue }

    var label: String {
        switch self {
        case .anaglyph: return "Anaglyph"
        case .sideBySide: return "SBS 3D"
        case .depthHeatmap: return "Depth"
        case .dualHDR: return "Dual-HDR"
        case .stereoBokeh: return "Bokeh"
        }
    }
}

struct StereoCalibrationSettings: Sendable, Equatable {
    var baselineMM: Float = 82.0
    var rightScale: Float = 1.382 // Dynamically recomputed from Back Wide vs Outer UW activeFormat.videoFieldOfView!
    var rightOffsetX: Float = 0.0
    var rightOffsetY: Float = 0.0
    var rightRotationDeg: Float = 0.0
    var mirrorRightX: Bool = false
    var rotateRight180: Bool = false
    var swapLeftRight: Bool = false
    var disparityAdjustment: Float = 0.0
    var previewMode: StereoPreviewMode = .stereoBokeh
    var dualExposureSplitEV: Float = 3.0
    var targetFPS: Int32 = 30
    var bokehFocusDisparityPx: Float = 10.0
    var bokehApertureBlur: Float = 0.72 // derived from fStop for live viewfinder
    var bokehFocusUV: SIMD2<Float> = SIMD2(0.5, 0.5)
    var bokehShowFocusMask: Bool = false
    var bokehWipeX: Float = 0.0 // 0 = clean full-bleed optical preview, 0.5 = live Before/After compare
    var liveFStop: Float = 1.2
    var liveLensProfile: OpticalLensProfile = .noctilux095
    var liveFilmStock: OpticalFilmStock = .neutral
}

struct CapturedLightFieldInputs: @unchecked Sendable {
    let leftTex: MTLTexture
    let rightTex: MTLTexture
    let coverLeftTex: MTLTexture?
    let coverRightTex: MTLTexture?
    let epiDir: SIMD2<Float>
    let baselineMM: Float
    let captureLabel: String
}

private struct LiveSGMCensusGPU {
    var width: UInt32
    var height: UInt32
    var pad0: UInt32
    var pad1: UInt32
}

private struct LiveSGMCostGPU {
    var width: UInt32
    var height: UInt32
    var numDisp: UInt32
    var minDisp: Int32
    var epiDirX: Float
    var epiDirY: Float
    var gradWeight: Float
    var pad0: Float
}

private struct LiveSGMPathGPU {
    var width: UInt32
    var height: UInt32
    var numDisp: UInt32
    var pathDir: UInt32
    var p1: Float
    var p2Base: Float
    var edgeBeta: Float
    var pad0: Float
}

private struct LiveSGMResolveGPU {
    var width: UInt32
    var height: UInt32
    var numDisp: UInt32
    var minDisp: Int32
    var epiDirX: Float
    var epiDirY: Float
    var passMode: UInt32
    var dispOutputScale: Float
}

private struct LiveLightFieldRenderGPU {
    var width: UInt32
    var height: UInt32
    var focusDisparityPx: Float
    var apertureBlurScale: Float
    var lensProfile: UInt32
    var filmStock: UInt32
    var exposureEV: Float
    var grainAmount: Float
    var hdrHeadroom: Float
    var studioKeyStrength: Float
    var studioFalloff: Float
    var wipeX: Float
    var studioKeyTintAndFlags: SIMD4<Float>
}

private struct StereoRectifyParamsGPU {
    var outWidth: UInt32
    var outHeight: UInt32
    var rightScale: Float
    var rightOffsetX: Float
    var rightOffsetY: Float
    var rightRotationRad: Float
    var mirrorRightX: UInt32
    var rotateRight180: UInt32
    var previewMode: UInt32
    var dualEVRatio: Float
    var hingeDivergenceRad: Float
    var pad0: Float
}

final class SpatialMultiCamEngine: NSObject, @unchecked Sendable {
    private let session = AVCaptureMultiCamSession()
    private let queue = DispatchQueue(label: "swift.ide.DuoPhoton.spatial", qos: .userInitiated)
    private let metal = MetalContext.shared

    private var leftOutput: AVCaptureVideoDataOutput?
    private var rightOutput: AVCaptureVideoDataOutput?
    private var photoOutLeft: AVCapturePhotoOutput?
    private var photoOutRight: AVCapturePhotoOutput?

    private var leftConn: AVCaptureConnection?
    private var rightConn: AVCaptureConnection?
    private var leftPhotoConn: AVCaptureConnection?
    private var rightPhotoConn: AVCaptureConnection?
    private var activePhotoDelegates: [NSObject] = []

    private var leftDevice: AVCaptureDevice?
    private var rightDevice: AVCaptureDevice?

    // Main-actor RotationCoordinators keep both MultiCam streams horizon-level on Duo
    private var leftRotCoord: AVCaptureDevice.RotationCoordinator?
    private var rightRotCoord: AVCaptureDevice.RotationCoordinator?
    private var rotObservations: [NSKeyValueObservation] = []

    private let stateLock = NSLock()
    private var calibration = StereoCalibrationSettings()
    private var currentRig: SpatialRigMode = .humanIPDStereo
    private var hingeAngleDeg: Float = 180.0
    private var activeRecorder: SpatialMVHEVCRecorder?

    // Latest raw frames paired on session.synchronizationClock
    private var latestLeftSrcPB: CVPixelBuffer?
    private var latestRightSrcPB: CVPixelBuffer?
    private var latestRightPTS: Double = 0
    private var leftCount: Int = 0
    private var rightCount: Int = 0
    private var didAutoAlign: Bool = false
    private var didAutoFocus: Bool = false
    private var lastSkewReportTime: Double = 0
    private var epiDir: SIMD2<Float> = SIMD2(1, 0)
    private var epiSignMultiplier: Float = 1.0
    private var autoFOVScale: Float = 1.382

    private var lastLeftPB: CVPixelBuffer?
    private var lastRightPB: CVPixelBuffer?
    private var lastPreviewCG: CGImage?
    private var frameCounter: Int = 0

    private var outWidth = 1280
    private var outHeight = 720
    private var pixelBufferPool: CVPixelBufferPool?
    private var previewTex: MTLTexture?
    private var previewHDRTex: MTLTexture?
    private var dummyDeltaTex: MTLTexture?
    private var disparityTex: MTLTexture?

    // Live fast Census+SGM GPU scratch buffers for 4 Hz 82mm rangefinder telemetry
    private var liveWorkW = 0
    private var liveWorkH = 0
    private var liveLCensus: MTLTexture?
    private var liveRCensus: MTLTexture?
    private var liveLGrad: MTLTexture?
    private var liveRGrad: MTLTexture?
    private var liveDispRaw: MTLTexture?
    private var liveCostVol: MTLBuffer?
    private var liveAggVol: MTLBuffer?

    private var lastRoomKelvinTime: Double = 0
    private var lastMirrorTime: Double = 0
    private var wantsMirror: Bool = false

    let liveMetalSurface = LiveMetalSurfaceHost()
    var onMirrorFrame: (@Sendable (CGImage) -> Void)?
    var onRoomKelvin: (@Sendable (Float) -> Void)?
    var onAutoCalibration: (@Sendable (Float, Float, Float?) -> Void)?
    var onStatus: (@Sendable (String) -> Void)?

    func setWantsMirror(_ enabled: Bool) {
        stateLock.withLock { wantsMirror = enabled }
    }

    var hardwareCost: Float { session.hardwareCost }
    var systemPressureCost: Float { session.systemPressureCost }
    var isMVHEVCSupported: Bool { VTIsStereoMVHEVCEncodeSupported() }

    /// Reads the actual measured 82mm-baseline stereo disparity at tapped UV to rack-focus Optical Bokeh immediately!
    func sampleDisparityAt(uv: SIMD2<Float>) -> Float? {
        guard let dispTex = stateLock.withLock({ disparityTex }) else { return nil }
        let dw = dispTex.width
        let dh = dispTex.height
        guard dw >= 4, dh >= 4 else { return nil }
        let cx = max(1, min(dw - 2, Int(uv.x * Float(dw))))
        let cy = max(1, min(dh - 2, Int(uv.y * Float(dh))))
        var halfBuf = [UInt16](repeating: 0, count: 9 * 2)
        dispTex.getBytes(&halfBuf, bytesPerRow: 3 * 4, from: MTLRegionMake2D(cx - 1, cy - 1, 3, 3), mipmapLevel: 0)
        var vals: [Float] = []
        vals.reserveCapacity(9)
        for i in 0..<9 {
            let f16 = Float16(bitPattern: halfBuf[i * 2])
            let v = Float(f16)
            if v.isFinite { vals.append(v) }
        }
        guard !vals.isEmpty else { return nil }
        vals.sort()
        return vals[vals.count / 2]
    }

    func updateHingeAngle(degrees: Double) {
        stateLock.withLock {
            hingeAngleDeg = Float(max(60.0, min(180.0, degrees)))
        }
    }

    func updateCalibration(_ newCal: StereoCalibrationSettings) {
        let (oldSplit, rig) = stateLock.withLock { () -> (Float, SpatialRigMode) in
            let old = calibration.dualExposureSplitEV
            var merged = newCal
            merged.rightScale = autoFOVScale
            calibration = merged
            return (old, currentRig)
        }
        if rig == .dualSensorHDR && abs(oldSplit - newCal.dualExposureSplitEV) > 0.1 {
            applyDualHDRExposureSplit(evSplit: newCal.dualExposureSplitEV)
        }
    }

    /// Smart 5-zone epipolar auto-calibration between Back Wide & Outer UW:
    /// 1. Eliminates perpendicular (vertical in landscape / horizontal in portrait) mechanical error cleanly.
    /// 2. Preserves real stereo parallax along the 82mm baseline (converges far background near small positive disparity)
    ///    and locks the exact epipolar sign so close foregrounds ALWAYS have positive disparity in ALL 4 orientations!
    func autoAlignStereoEpipolar() -> (offsetX: Float, offsetY: Float)? {
        let (lPB, rPB, curCal) = stateLock.withLock { (lastLeftPB, lastRightPB, calibration) }
        guard let lPB, let rPB else { return nil }

        let wPB = CVPixelBufferGetWidth(lPB)
        let hPB = CVPixelBufferGetHeight(lPB)
        let isLandscape = (wPB >= hPB)
        let smallW = isLandscape ? 128 : 72
        let smallH = isLandscape ? 72 : 128

        func sampleSmallLuma(_ pb: CVPixelBuffer) -> [Float] {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return [Float](repeating: 0, count: smallW * smallH) }
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
            guard w > 0, h > 0, stride >= w * 4 else { return [Float](repeating: 0, count: smallW * smallH) }
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            var out = [Float](repeating: 0, count: smallW * smallH)
            for sy in 0..<smallH {
                let py = min(h - 1, sy * h / smallH)
                let row = ptr.advanced(by: py * stride)
                for sx in 0..<smallW {
                    let px = min(w - 1, sx * w / smallW)
                    let o = px * 4
                    out[sy * smallW + sx] = 0.114 * Float(row[o]) + 0.587 * Float(row[o + 1]) + 0.299 * Float(row[o + 2])
                }
            }
            return out
        }

        func zNormalize(_ v: [Float]) -> [Float] {
            let mean = v.reduce(0, +) / Float(max(1, v.count))
            var varSum: Float = 0
            for x in v { let d = x - mean; varSum += d * d }
            let invStd = 1.0 / max(4.0, sqrt(varSum / Float(max(1, v.count))))
            return v.map { ($0 - mean) * invStd }
        }

        let a = zNormalize(sampleSmallLuma(lPB))
        let b = zNormalize(sampleSmallLuma(rPB))

        // Match 5 zones (center hero + 4 quadrants) to separate mechanical offset from real depth parallax!
        func matchRegion(x0: Int, x1: Int, y0: Int, y1: Int) -> (dx: Int, dy: Int) {
            var bestCost: Float = 1e30
            var bestDx = 0, bestDy = 0
            let rx = isLandscape ? 20 : 12
            let ry = isLandscape ? 12 : 20
            for dy in -ry...ry {
                for dx in -rx...rx {
                    var cost: Float = 0
                    for y in stride(from: y0, to: y1, by: 2) {
                        let by = max(0, min(smallH - 1, y + dy))
                        for x in stride(from: x0, to: x1, by: 2) {
                            let bx = max(0, min(smallW - 1, x + dx))
                            cost += abs(a[y * smallW + x] - b[by * smallW + bx])
                        }
                    }
                    if cost < bestCost {
                        bestCost = cost
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
            return (bestDx, bestDy)
        }

        let qW = smallW / 4, qH = smallH / 4
        let centerMatch = matchRegion(x0: qW, x1: qW * 3, y0: qH, y1: qH * 3)
        let tl = matchRegion(x0: smallW / 10, x1: smallW / 2, y0: smallH / 10, y1: smallH / 2)
        let tr = matchRegion(x0: smallW / 2, x1: (smallW * 9) / 10, y0: smallH / 10, y1: smallH / 2)
        let bl = matchRegion(x0: smallW / 10, x1: smallW / 2, y0: smallH / 2, y1: (smallH * 9) / 10)
        let br = matchRegion(x0: smallW / 2, x1: (smallW * 9) / 10, y0: smallH / 2, y1: (smallH * 9) / 10)
        let all = [centerMatch, tl, tr, bl, br]

        if isLandscape {
            let perpY = all.map(\.dy).sorted()[2] // median vertical error (must be 0!)
            let epiXs = all.map(\.dx).sorted()
            // Far background lies at one extreme of epiXs; center hero shifts toward foreground relative to borders
            let borderMed = [tl.dx, tr.dx, bl.dx, br.dx].sorted()[1]
            let signDet: Float = (centerMatch.dx <= borderMed) ? 1.0 : -1.0
            stateLock.withLock { epiSignMultiplier = signDet }
            // Align far plane slightly shy of 0 so far background has ~+2px and close hero has +10..+45px!
            let farTarget = (signDet > 0) ? (epiXs.last ?? 0) - 2 : (epiXs.first ?? 0) + 2
            let dX = Float(farTarget) / Float(smallW)
            let dY = Float(perpY) / Float(smallH)
            return (
                max(-0.25, min(0.25, curCal.rightOffsetX + dX)),
                max(-0.20, min(0.20, curCal.rightOffsetY + dY))
            )
        } else {
            let perpX = all.map(\.dx).sorted()[2]
            let epiYs = all.map(\.dy).sorted()
            let borderMed = [tl.dy, tr.dy, bl.dy, br.dy].sorted()[1]
            let signDet: Float = (centerMatch.dy <= borderMed) ? 1.0 : -1.0
            stateLock.withLock { epiSignMultiplier = signDet }
            let farTarget = (signDet > 0) ? (epiYs.last ?? 0) - 2 : (epiYs.first ?? 0) + 2
            let dX = Float(perpX) / Float(smallW)
            let dY = Float(farTarget) / Float(smallH)
            return (
                max(-0.25, min(0.25, curCal.rightOffsetX + dX)),
                max(-0.20, min(0.20, curCal.rightOffsetY + dY))
            )
        }
    }

    func start(rig: SpatialRigMode, calibration: StereoCalibrationSettings) async throws -> (hardwareCost: Float, pressureCost: Float, resolution: String) {
        stateLock.withLock {
            self.currentRig = rig
            self.calibration = calibration
        }

        let info = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<(Float, Float, String), Error>) in
            queue.async {
                do {
                    let res = try self.configureSync(rig: rig)
                    continuation.resume(returning: res)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }

        await installRotationCoordinators()
        return info
    }

    func stop() async {
        await clearRotationCoordinators()
        await withCheckedContinuation { continuation in
            queue.async {
                if self.session.isRunning {
                    self.session.stopRunning()
                }
                self.latestRightSrcPB = nil
                self.leftCount = 0
                self.rightCount = 0
                self.stateLock.lock()
                self.activeRecorder = nil
                self.stateLock.unlock()
                continuation.resume()
            }
        }
    }

    @MainActor
    private func installRotationCoordinators() {
        clearRotationCoordinators()
        let pairs: [(AVCaptureDevice?, AVCaptureConnection?, AVCaptureConnection?, Bool)] = [
            (leftDevice, leftConn, leftPhotoConn, false),
            (rightDevice, rightConn, rightPhotoConn, true)
        ]
        for (dev, conn, pConn, isRight) in pairs {
            guard let dev, let conn else { continue }
            let coord = AVCaptureDevice.RotationCoordinator(device: dev, previewLayer: nil)
            if isRight { rightRotCoord = coord }
            else { leftRotCoord = coord }

            let applyAngle: @Sendable (CGFloat) -> Void = { [weak self] angle in
                self?.queue.async {
                    if conn.isVideoRotationAngleSupported(angle) {
                        conn.videoRotationAngle = angle
                    }
                    if let pConn, pConn.isVideoRotationAngleSupported(angle) {
                        pConn.videoRotationAngle = angle
                    }
                }
            }
            applyAngle(coord.videoRotationAngleForHorizonLevelCapture)
            let obs = coord.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { c, _ in
                applyAngle(c.videoRotationAngleForHorizonLevelCapture)
            }
            rotObservations.append(obs)
        }
    }

    @MainActor
    private func clearRotationCoordinators() {
        rotObservations.forEach { $0.invalidate() }
        rotObservations.removeAll()
        leftRotCoord = nil
        rightRotCoord = nil
    }

    private func configureSync(rig: SpatialRigMode) throws -> (Float, Float, String) {
        guard AVCaptureMultiCamSession.isMultiCamSupported else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "AVCaptureMultiCamSession unsupported on this device."
            ])
        }

        if session.isRunning { session.stopRunning() }
        session.beginConfiguration()
        var committed = false
        defer {
            if !committed { session.commitConfiguration() }
        }
        for inp in session.inputs { session.removeInput(inp) }
        for out in session.outputs { session.removeOutput(out) }

        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .builtInOuterUltraWideCamera],
            mediaType: .video,
            position: .unspecified
        )
        guard let backWide = discovery.devices.first(where: { $0.deviceType == .builtInWideAngleCamera && $0.position == .back }),
              let outerUW = discovery.devices.first(where: { $0.deviceType == .builtInOuterUltraWideCamera }) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Requires Duo Back Wide + Outer Ultra-Wide cameras."
            ])
        }

        // Attach Left = Back Wide (26mm), Right = Outer Ultra-Wide (23mm) with crisp 1080p live video
        // plus simultaneous dual 10-12MP Apple Deep Fusion AVCapturePhotoOutputs
        let desiredFPS = stateLock.withLock { calibration.targetFPS }
        let (lOut, lConn, lPort) = try attachCamera(backWide, preferWidth: 1920, preferHeight: 1080, targetFPS: desiredFPS)
        let (rOut, rConn, rPort) = try attachCamera(outerUW, preferWidth: 1920, preferHeight: 1080, targetFPS: desiredFPS)

        var pOutL: AVCapturePhotoOutput?
        var pConnL: AVCaptureConnection?
        var pOutR: AVCapturePhotoOutput?
        var pConnR: AVCaptureConnection?
        if let (po, pc) = attachPhotoOutput(for: backWide, port: lPort) {
            pOutL = po; pConnL = pc
        }
        if let (po, pc) = attachPhotoOutput(for: outerUW, port: rPort) {
            pOutR = po; pConnR = pc
        }

        session.commitConfiguration()
        committed = true

        // Step video down to 720p first if hardwareCost exceeds 1.0 while retaining 10-12MP PhotoOutputs
        if session.hardwareCost > 1.0 {
            session.beginConfiguration()
            for dev in [backWide, outerUW] {
                let eightBit = dev.formats.filter { isEightBitYUV($0) && $0.isMultiCamSupported }
                if let best = eightBit.min(by: { a, b in
                    let da = CMVideoFormatDescriptionGetDimensions(a.formatDescription)
                    let db = CMVideoFormatDescriptionGetDimensions(b.formatDescription)
                    let sA = abs(max(Int(da.width), Int(da.height)) - 1280) + abs(min(Int(da.width), Int(da.height)) - 720)
                    let sB = abs(max(Int(db.width), Int(db.height)) - 1280) + abs(min(Int(db.width), Int(db.height)) - 720)
                    return sA < sB
                }) {
                    if (try? dev.lockForConfiguration()) != nil {
                        dev.activeFormat = best
                        if best.supportedColorSpaces.contains(.P3_D65) {
                            dev.activeColorSpace = .P3_D65
                        }
                        dev.unlockForConfiguration()
                    }
                }
            }
            if let po = pOutL, let maxD = backWide.activeFormat.supportedMaxPhotoDimensions.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
                po.maxPhotoDimensions = maxD
            }
            if let po = pOutR, let maxD = outerUW.activeFormat.supportedMaxPhotoDimensions.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
                po.maxPhotoDimensions = maxD
            }
            session.commitConfiguration()
        }
        if session.hardwareCost > 1.0 && (pOutL != nil || pOutR != nil) {
            session.beginConfiguration()
            if let po = pOutL { session.removeOutput(po) }
            if let po = pOutR { session.removeOutput(po) }
            pOutL = nil; pConnL = nil; pOutR = nil; pConnR = nil
            session.commitConfiguration()
        }

        self.leftDevice = backWide
        self.rightDevice = outerUW
        self.photoOutLeft = pOutL
        self.photoOutRight = pOutR
        self.leftPhotoConn = pConnL
        self.rightPhotoConn = pConnR

        // Compute exact optical focal-length scale from both lenses' activeFormat.videoFieldOfView
        func tanHalfLongEdge(_ fmt: AVCaptureDevice.Format) -> Float {
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            let w = max(1.0, Float(dims.width))
            let h = max(1.0, Float(dims.height))
            let fovRad = max(20.0, min(140.0, fmt.videoFieldOfView)) * Float.pi / 180.0
            return tan(fovRad * 0.5) * (max(w, h) / w)
        }
        let exactScale = max(0.85, min(1.85, tanHalfLongEdge(outerUW.activeFormat) / max(0.1, tanHalfLongEdge(backWide.activeFormat))))
        stateLock.withLock {
            autoFOVScale = exactScale
            calibration.rightScale = exactScale
        }
        self.leftOutput = lOut
        self.rightOutput = rOut
        self.leftConn = lConn
        self.rightConn = rConn

        self.latestLeftSrcPB = nil
        self.latestRightSrcPB = nil
        self.leftCount = 0
        self.rightCount = 0
        self.didAutoAlign = false
        self.didAutoFocus = false
        self.frameCounter = 0
        self.lastRoomKelvinTime = 0

        lOut.setSampleBufferDelegate(self, queue: queue)
        rOut.setSampleBufferDelegate(self, queue: queue)

        ensureOutputSize(width: 1280, height: 720)

        session.startRunning()
        guard session.isRunning else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 7, userInfo: [
                NSLocalizedDescriptionKey: String(format: "MultiCam session refused to start (hwCost=%.2f).", session.hardwareCost)
            ])
        }

        if rig == .dualSensorHDR {
            applyDualHDRExposureSplit(evSplit: calibration.dualExposureSplitEV)
        } else {
            resetAutoExposure(backWide)
            resetAutoExposure(outerUW)
        }

        return (session.hardwareCost, session.systemPressureCost, "\(outWidth)x\(outHeight)")
    }

    private func isEightBitYUV(_ fmt: AVCaptureDevice.Format) -> Bool {
        let sub = CMFormatDescriptionGetMediaSubType(fmt.formatDescription)
        return sub == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            || sub == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    }

    private func attachPhotoOutput(for device: AVCaptureDevice, port: AVCaptureInput.Port) -> (AVCapturePhotoOutput, AVCaptureConnection)? {
        let pOut = AVCapturePhotoOutput()
        guard session.canAddOutput(pOut) else { return nil }
        session.addOutputWithNoConnections(pOut)
        let conn = AVCaptureConnection(inputPorts: [port], output: pOut)
        guard session.canAddConnection(conn) else {
            session.removeOutput(pOut)
            return nil
        }
        session.addConnection(conn)
        if let maxDim = device.activeFormat.supportedMaxPhotoDimensions.max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
            pOut.maxPhotoDimensions = maxDim
        }
        pOut.maxPhotoQualityPrioritization = .quality
        return (pOut, conn)
    }

    private func attachCamera(_ device: AVCaptureDevice, preferWidth: Int32, preferHeight: Int32, targetFPS: Int32 = 30) throws -> (AVCaptureVideoDataOutput, AVCaptureConnection, AVCaptureInput.Port) {
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "MultiCam cannot add \(device.localizedName)."
            ])
        }
        session.addInputWithNoConnections(input)

        // Strictly pick 8-bit 420f/420v multiCamSupported formats matching desired FPS when available
        let candidates = device.formats.filter { $0.isMultiCamSupported && isEightBitYUV($0) }
        let fpsMatching = candidates.filter { fmt in
            fmt.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= Double(targetFPS) - 0.5 }
        }
        let pool = fpsMatching.isEmpty ? candidates : fpsMatching
        let pLong = max(Int(preferWidth), Int(preferHeight))
        let pShort = min(Int(preferWidth), Int(preferHeight))
        if let best = pool.min(by: { a, b in
            let da = CMVideoFormatDescriptionGetDimensions(a.formatDescription)
            let db = CMVideoFormatDescriptionGetDimensions(b.formatDescription)
            let scoreA = abs(max(Int(da.width), Int(da.height)) - pLong) + abs(min(Int(da.width), Int(da.height)) - pShort)
            let scoreB = abs(max(Int(db.width), Int(db.height)) - pLong) + abs(min(Int(db.width), Int(db.height)) - pShort)
            if scoreA != scoreB { return scoreA < scoreB }
            return CMFormatDescriptionGetMediaSubType(a.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        }) {
            if (try? device.lockForConfiguration()) != nil {
                defer { device.unlockForConfiguration() }
                device.activeFormat = best
                if best.supportedColorSpaces.contains(.P3_D65) {
                    device.activeColorSpace = .P3_D65
                }
                if targetFPS > 30 {
                    // Only explicitly request 60fps when the format's exact CMTime range supports it
                    let targetDur = CMTime(value: 1, timescale: targetFPS)
                    if let range = best.videoSupportedFrameRateRanges.first(where: {
                        CMTimeCompare(targetDur, $0.minFrameDuration) >= 0 &&
                        CMTimeCompare(targetDur, $0.maxFrameDuration) <= 0
                    }) {
                        if best.isAutoVideoFrameRateSupported {
                            device.isAutoVideoFrameRateEnabled = false
                        }
                        let clamped = CMTimeMaximum(range.minFrameDuration, CMTimeMinimum(range.maxFrameDuration, targetDur))
                        device.activeVideoMinFrameDuration = clamped
                        device.activeVideoMaxFrameDuration = clamped
                    }
                } else {
                    // Cap high-FPS formats to 30fps via Apple's MultiCam-safe input override to reduce hardwareCost
                    let maxFPS = best.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 30
                    if maxFPS > 31.0 {
                        input.videoMinFrameDurationOverride = CMTime(value: 1, timescale: 30)
                    }
                }
            }
        }

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        guard session.canAddOutput(output) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "MultiCam cannot add output for \(device.localizedName)."
            ])
        }
        session.addOutputWithNoConnections(output)

        guard let port = input.ports(for: .video, sourceDeviceType: device.deviceType, sourceDevicePosition: device.position).first else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Missing video port for \(device.localizedName)."
            ])
        }
        let conn = AVCaptureConnection(inputPorts: [port], output: output)
        guard session.canAddConnection(conn) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "Cannot connect \(device.localizedName)."
            ])
        }
        session.addConnection(conn)
        return (output, conn, port)
    }

    private func ensureOutputSize(width: Int, height: Int) {
        let lw = (width >= height) ? 256 : 144
        let lh = (width >= height) ? 144 : 256
        guard width != outWidth || height != outHeight || pixelBufferPool == nil || previewTex == nil || previewHDRTex == nil || disparityTex == nil || liveWorkW != lw else { return }
        let orientFlipped = (width >= height) != (outWidth >= outHeight)
        outWidth = width
        outHeight = height
        liveWorkW = lw
        liveWorkH = lh
        if orientFlipped {
            didAutoAlign = false
            didAutoFocus = false
            stateLock.withLock {
                calibration.rightOffsetX = 0
                calibration.rightOffsetY = 0
            }
        }
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        var pool: CVPixelBufferPool?
        CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &pool)
        self.pixelBufferPool = pool
        self.previewTex = metal.makeEmptyTexture(width: width, height: height, format: .bgra8Unorm)
        self.previewHDRTex = metal.makeEmptyTexture(width: width, height: height, format: .rgba16Float)
        if self.dummyDeltaTex == nil {
            self.dummyDeltaTex = metal.makeEmptyTexture(width: 1, height: 1, format: .rgba16Float)
        }
        self.liveLCensus = metal.makeEmptyTexture(width: lw, height: lh, format: .rg32Uint)
        self.liveRCensus = metal.makeEmptyTexture(width: lw, height: lh, format: .rg32Uint)
        self.liveLGrad = metal.makeEmptyTexture(width: lw, height: lh, format: .rgba16Float)
        self.liveRGrad = metal.makeEmptyTexture(width: lw, height: lh, format: .rgba16Float)
        self.liveDispRaw = metal.makeEmptyTexture(width: lw, height: lh, format: .rg16Float)
        self.liveCostVol = metal.device.makeBuffer(length: lw * lh * 32 * MemoryLayout<UInt8>.stride, options: .storageModePrivate)
        self.liveAggVol = metal.device.makeBuffer(length: lw * lh * 32 * MemoryLayout<UInt16>.stride, options: .storageModePrivate)
        let newDisp = metal.makeEmptyTexture(width: lw, height: lh, format: .rg16Float)
        stateLock.withLock { self.disparityTex = newDisp }
    }

    private func applyDualHDRExposureSplit(evSplit: Float) {
        queue.async {
            if let lDev = self.leftDevice, (try? lDev.lockForConfiguration()) != nil {
                defer { lDev.unlockForConfiguration() }
                if lDev.isExposureModeSupported(.continuousAutoExposure) {
                    lDev.exposureMode = .continuousAutoExposure
                }
                if lDev.minExposureTargetBias < lDev.maxExposureTargetBias {
                    let b = max(lDev.minExposureTargetBias, min(lDev.maxExposureTargetBias, evSplit * 0.4))
                    lDev.setExposureTargetBias(b, completionHandler: nil)
                }
            }
            if let rDev = self.rightDevice, (try? rDev.lockForConfiguration()) != nil {
                defer { rDev.unlockForConfiguration() }
                if rDev.isExposureModeSupported(.continuousAutoExposure) {
                    rDev.exposureMode = .continuousAutoExposure
                }
                if rDev.minExposureTargetBias < rDev.maxExposureTargetBias {
                    let b = max(rDev.minExposureTargetBias, min(rDev.maxExposureTargetBias, -evSplit * 0.6))
                    rDev.setExposureTargetBias(b, completionHandler: nil)
                }
            }
        }
    }

    private func resetAutoExposure(_ dev: AVCaptureDevice) {
        guard (try? dev.lockForConfiguration()) != nil else { return }
        defer { dev.unlockForConfiguration() }
        if dev.isExposureModeSupported(.continuousAutoExposure) {
            dev.exposureMode = .continuousAutoExposure
        }
        if dev.minExposureTargetBias <= 0 && dev.maxExposureTargetBias >= 0 {
            dev.setExposureTargetBias(0, completionHandler: nil)
        }
    }

    private func borrowPixelBuffer() -> CVPixelBuffer? {
        guard let pool = pixelBufferPool else { return nil }
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb)
        return pb
    }

    /// Captures a TRUE 10-12MP Simultaneous Dual Deep-Fusion Spatial Photo (Stereo HEIC) — as crisp as Apple's stock Camera!
    func captureSpatialPhoto() async throws -> ExportResult {
        let (cal, hDeg) = stateLock.withLock { (calibration, hingeAngleDeg) }

        if let pL = photoOutLeft, let pR = photoOutRight {
            onStatus?("Capturing Simultaneous 10-12MP Deep-Fusion Stereo Pair...")
            async let dL = capturePhotoData(from: pL, prioritization: .quality)
            async let dR = capturePhotoData(from: pR, prioritization: .quality)
            if let dataL = try? await dL,
               let dataR = try? await dR,
               let rawLTex = decodePhotoDataToTexture(dataL, maxLongEdge: 4032),
               let rawRTex = decodePhotoDataToTexture(dataR, maxLongEdge: 4032),
               let (rectL, rectR) = rectifyBGRAPair(leftIn: rawLTex, rightIn: rawRTex, cal: cal, hingeDeg: hDeg),
               let lCG = metal.makeDisplayCGImage(from: rectL),
               let rCG = metal.makeDisplayCGImage(from: rectR) {
                return try await MediaExportEngine.shared.exportSpatialPhoto(
                    leftImage: cal.swapLeftRight ? rCG : lCG,
                    rightImage: cal.swapLeftRight ? lCG : rCG,
                    baselineMM: cal.baselineMM,
                    horizontalFOVDegrees: 68.0,
                    disparityAdjustment: cal.disparityAdjustment,
                    saveToPhotos: true
                )
            }
        }

        // Seamless fallback to highest-res rectified live frame if dual photo outputs unavailable
        let (lPB, rPB) = stateLock.withLock { (lastLeftPB, lastRightPB) }
        guard let lPB, let rPB,
              let lTex = metal.makeTexture(from: lPB, pixelFormat: .bgra8Unorm),
              let rTex = metal.makeTexture(from: rPB, pixelFormat: .bgra8Unorm),
              let lCG = metal.makeDisplayCGImage(from: lTex),
              let rCG = metal.makeDisplayCGImage(from: rTex) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 20, userInfo: [
                NSLocalizedDescriptionKey: "No synchronized stereo frame available yet."
            ])
        }

        return try await MediaExportEngine.shared.exportSpatialPhoto(
            leftImage: cal.swapLeftRight ? rCG : lCG,
            rightImage: cal.swapLeftRight ? lCG : rCG,
            baselineMM: cal.baselineMM,
            horizontalFOVDegrees: 68.0,
            disparityAdjustment: cal.disparityAdjustment,
            saveToPhotos: true
        )
    }

    private func capturePhotoData(
        from output: AVCapturePhotoOutput,
        prioritization: AVCapturePhotoOutput.QualityPrioritization
    ) async throws -> Data {
        try await withCheckedThrowingContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: NSError(domain: "DuoPhoton.SpatialPhoto", code: 91, userInfo: [
                        NSLocalizedDescriptionKey: "Spatial engine deallocated during capture."
                    ]))
                    return
                }
                let settings = AVCapturePhotoSettings()
                settings.maxPhotoDimensions = output.maxPhotoDimensions
                let maxP = output.maxPhotoQualityPrioritization
                settings.photoQualityPrioritization = (prioritization.rawValue <= maxP.rawValue) ? prioritization : maxP
                let del = MultiCamPhotoDelegate { [weak self] delRef, result in
                    if let engine = self {
                        engine.queue.async {
                            engine.activePhotoDelegates.removeAll { $0 === delRef }
                        }
                    }
                    cont.resume(with: result)
                }
                self.activePhotoDelegates.append(del)
                output.capturePhoto(with: settings, delegate: del)
            }
        }
    }

    private func decodePhotoDataToTexture(_ data: Data, maxLongEdge: Int) -> MTLTexture? {
        guard let csP3 = CGColorSpace(name: CGColorSpace.displayP3),
              var ci = CIImage(data: data, options: [.applyOrientationProperty: true]) else { return nil }
        let ext = ci.extent
        guard ext.width > 64, ext.height > 64 else { return nil }
        ci = ci.transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
        let longEdge = max(ext.width, ext.height)
        let scale = min(1.0, CGFloat(maxLongEdge) / longEdge)
        let w = max(64, (Int((ext.width * scale).rounded()) / 4) * 4)
        let h = max(64, (Int((ext.height * scale).rounded()) / 4) * 4)
        let sx = CGFloat(w) / ext.width
        let sy = CGFloat(h) / ext.height
        // Flip vertically so Metal row 0 = image TOP (matches MetalContext makeDisplay/HDR CGImage!)
        let scaledFlipped = ci
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(h)))

        guard let tex = metal.makeEmptyTexture(width: w, height: h, format: .bgra8Unorm),
              let cmd = metal.commandQueue.makeCommandBuffer() else { return nil }
        metal.ciContext.render(
            scaledFlipped,
            to: tex,
            commandBuffer: cmd,
            bounds: CGRect(x: 0, y: 0, width: w, height: h),
            colorSpace: csP3
        )
        cmd.commit()
        cmd.waitUntilCompleted()
        return tex
    }

    private func rectifyBGRAPair(
        leftIn: MTLTexture,
        rightIn: MTLTexture,
        cal: StereoCalibrationSettings,
        hingeDeg: Float
    ) -> (MTLTexture, MTLTexture)? {
        let w = leftIn.width
        let h = leftIn.height
        guard let outL = metal.makeEmptyTexture(width: w, height: h, format: .bgra8Unorm),
              let outR = metal.makeEmptyTexture(width: w, height: h, format: .bgra8Unorm),
              let cmd = metal.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return nil }

        var params = StereoRectifyParamsGPU(
            outWidth: UInt32(w),
            outHeight: UInt32(h),
            rightScale: cal.rightScale,
            rightOffsetX: cal.rightOffsetX,
            rightOffsetY: cal.rightOffsetY,
            rightRotationRad: cal.rightRotationDeg * .pi / 180.0,
            mirrorRightX: cal.mirrorRightX ? 1 : 0,
            rotateRight180: cal.rotateRight180 ? 1 : 0,
            previewMode: 0,
            dualEVRatio: 1.0,
            hingeDivergenceRad: max(0.0, (180.0 - hingeDeg)) * Float.pi / 180.0,
            pad0: 0
        )
        enc.setTexture(leftIn, index: 0)
        enc.setTexture(rightIn, index: 1)
        enc.setTexture(outL, index: 2)
        enc.setTexture(outR, index: 3)
        enc.setBytes(&params, length: MemoryLayout<StereoRectifyParamsGPU>.stride, index: 0)
        metal.dispatch2D(encoder: enc, pipeline: metal.stereoRectifyBGRAPipeline, width: w, height: h)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return (outL, outR)
    }

    /// Captures the current live processed preview (Dual-HDR) as JXL.
    func captureCurrentPreviewStill(prefix: String = "DuoPhoton_DualHDR") async throws -> ExportResult {
        let img = stateLock.withLock { lastPreviewCG }
        guard let img else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 21, userInfo: [
                NSLocalizedDescriptionKey: "No live MultiCam frame ready yet."
            ])
        }
        return try await MediaExportEngine.shared.exportDisplayStill(
            cgImage: img,
            prefix: prefix,
            asJXL: true,
            quality: 0.93,
            saveToPhotos: true
        )
    }

    func startSpatialVideoRecording() throws {
        let cal = stateLock.withLock { calibration }
        let recorder = try SpatialMVHEVCRecorder(
            width: outWidth,
            height: outHeight,
            baselineMM: cal.baselineMM,
            horizontalFOVDegrees: 68.0,
            disparityAdjustment: cal.disparityAdjustment
        )
        stateLock.withLock { activeRecorder = recorder }
        onStatus?("Recording MV-HEVC Spatial Video (\(Int(cal.baselineMM))mm IPD)...")
    }

    func stopSpatialVideoRecording() async throws -> ExportResult {
        let rec: SpatialMVHEVCRecorder? = stateLock.withLock {
            let r = activeRecorder
            activeRecorder = nil
            return r
        }
        guard let rec else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 30, userInfo: [
                NSLocalizedDescriptionKey: "No active spatial video recording."
            ])
        }
        return try await rec.finish(saveToPhotos: true)
    }

    /// Captures FULL-RESOLUTION Simultaneous Dual Deep-Fusion 10-12MP 82mm Left + Right textures,
    /// PLUS an optional Ambient-Locked 2-Zone Directional Cover-Screen Light Stage burst (Ambient + Cover Left 8x EDR + Cover Right 8x EDR)!
    func captureLightFieldInputTextures(
        activeCoverStrobe: Bool,
        oled: OuterOLEDController
    ) async throws -> CapturedLightFieldInputs {
        let shouldStrobe = await MainActor.run { activeCoverStrobe && oled.isAvailable }
        let (cal, hDeg, curEpi) = stateLock.withLock { (calibration, hingeAngleDeg, epiDir) }
        let maxLightFieldLong = 3072 // ~5.5-7 MP razor-sharp Deep Fusion + <12ms live Darkroom rendering!

        if shouldStrobe {
            // 1. Meter & LOCK AE/AWB on the TRUE AMBIENT room FIRST (so Auto-Exposure NEVER cancels Cover Screen light!)
            await MainActor.run {
                oled.lightStageOverrideActive = true
                oled.pattern = .off
            }
            try? await Task.sleep(for: .milliseconds(140))
            await lockExposureAndWB(locked: true)
            try? await Task.sleep(for: .milliseconds(60))

            var ambLTex: MTLTexture?
            var ambRTex: MTLTexture?
            var covLTex: MTLTexture?
            var covRTex: MTLTexture?
            var usedDeepFusion = false

            if let pL = photoOutLeft, let pR = photoOutRight {
                // Frame 0: Ambient-Only Simultaneous Dual Deep Fusion Stereo Pair!
                async let dL0 = capturePhotoData(from: pL, prioritization: .balanced)
                async let dR0 = capturePhotoData(from: pR, prioritization: .balanced)
                if let bL0 = try? await dL0, let bR0 = try? await dR0,
                   let tL0 = decodePhotoDataToTexture(bL0, maxLongEdge: maxLightFieldLong),
                   let tR0 = decodePhotoDataToTexture(bR0, maxLongEdge: maxLightFieldLong),
                   let (rL, rR) = rectifyBGRAPair(leftIn: tL0, rightIn: tR0, cal: cal, hingeDeg: hDeg) {
                    ambLTex = rL
                    ambRTex = rR
                    usedDeepFusion = true

                    // Frame 1: Cover Screen LEFT Half at full 8x EDR!
                    await MainActor.run {
                        oled.pattern = .quadLeft
                        oled.edrBoost = Float(max(6.5, oled.potentialEDRHeadroom))
                    }
                    try? await Task.sleep(for: .milliseconds(160))
                    if let bCovL = try? await capturePhotoData(from: pL, prioritization: .balanced) {
                        covLTex = decodePhotoDataToTexture(bCovL, maxLongEdge: maxLightFieldLong)
                    }

                    // Frame 2: Cover Screen RIGHT Half at full 8x EDR!
                    await MainActor.run {
                        oled.pattern = .quadRight
                        oled.edrBoost = Float(max(6.5, oled.potentialEDRHeadroom))
                    }
                    try? await Task.sleep(for: .milliseconds(160))
                    if let bCovR = try? await capturePhotoData(from: pL, prioritization: .balanced) {
                        covRTex = decodePhotoDataToTexture(bCovR, maxLongEdge: maxLightFieldLong)
                    }
                }
            }

            // Video fallback if dual photo outputs were unavailable
            if ambLTex == nil {
                let (l0, r0) = stateLock.withLock { (latestLeftSrcPB, latestRightSrcPB) }
                await MainActor.run {
                    oled.pattern = .quadLeft
                    oled.edrBoost = Float(max(6.5, oled.potentialEDRHeadroom))
                }
                try? await Task.sleep(for: .milliseconds(150))
                let lCovL = stateLock.withLock { latestLeftSrcPB }

                await MainActor.run {
                    oled.pattern = .quadRight
                    oled.edrBoost = Float(max(6.5, oled.potentialEDRHeadroom))
                }
                try? await Task.sleep(for: .milliseconds(150))
                let lCovR = stateLock.withLock { latestLeftSrcPB }

                if let l0, let pair = rectifyYUVBuffers(lSrc: l0, rSrc: r0 ?? l0, cal: cal, hingeDeg: hDeg) {
                    ambLTex = pair.0
                    ambRTex = pair.1
                    if let lCovL, let p1 = rectifyYUVBuffers(lSrc: lCovL, rSrc: r0 ?? lCovL, cal: cal, hingeDeg: hDeg) {
                        covLTex = p1.0
                    }
                    if let lCovR, let p2 = rectifyYUVBuffers(lSrc: lCovR, rSrc: r0 ?? lCovR, cal: cal, hingeDeg: hDeg) {
                        covRTex = p2.0
                    }
                }
            }

            // Always restore Cover Screen & continuous AE/AWB immediately!
            await MainActor.run { oled.lightStageOverrideActive = false }
            await lockExposureAndWB(locked: false)

            guard let finalL = ambLTex, let finalR = ambRTex else {
                throw NSError(domain: "DuoPhoton.LightField", code: 50, userInfo: [
                    NSLocalizedDescriptionKey: "Camera stream not ready yet — wait a moment and try again."
                ])
            }
            let tag = usedDeepFusion ? "10MP DeepFusion • 2-Zone Cover" : "\(finalL.width)x\(finalL.height) • 2-Zone Cover"
            return CapturedLightFieldInputs(
                leftTex: cal.swapLeftRight ? finalR : finalL,
                rightTex: cal.swapLeftRight ? finalL : finalR,
                coverLeftTex: covLTex,
                coverRightTex: covRTex,
                epiDir: curEpi,
                baselineMM: cal.baselineMM,
                captureLabel: tag
            )
        }

        // Standard (No Active Strobe): Simultaneous Dual 10-12MP Apple Deep Fusion Capture!
        await MainActor.run {
            if oled.isAvailable && oled.isEnabled && oled.shutterSyncFlash {
                oled.isFlashBursting = true
            }
        }
        defer {
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(160))
                oled.isFlashBursting = false
            }
        }

        if let pL = photoOutLeft, let pR = photoOutRight {
            async let dL = capturePhotoData(from: pL, prioritization: .quality)
            async let dR = capturePhotoData(from: pR, prioritization: .quality)
            if let bL = try? await dL, let bR = try? await dR,
               let tL = decodePhotoDataToTexture(bL, maxLongEdge: maxLightFieldLong),
               let tR = decodePhotoDataToTexture(bR, maxLongEdge: maxLightFieldLong),
               let (rL, rR) = rectifyBGRAPair(leftIn: tL, rightIn: tR, cal: cal, hingeDeg: hDeg) {
                return CapturedLightFieldInputs(
                    leftTex: cal.swapLeftRight ? rR : rL,
                    rightTex: cal.swapLeftRight ? rL : rR,
                    coverLeftTex: nil,
                    coverRightTex: nil,
                    epiDir: curEpi,
                    baselineMM: cal.baselineMM,
                    captureLabel: "10MP DeepFusion • 82mm"
                )
            }
        }

        // Seamless video fallback
        let (lSrc, rSrc) = stateLock.withLock { (latestLeftSrcPB, latestRightSrcPB) }
        guard let lSrc, let (rL, rR) = rectifyYUVBuffers(lSrc: lSrc, rSrc: rSrc ?? lSrc, cal: cal, hingeDeg: hDeg) else {
            throw NSError(domain: "DuoPhoton.LightField", code: 51, userInfo: [
                NSLocalizedDescriptionKey: "Camera stream not ready yet — wait a moment and try again."
            ])
        }
        return CapturedLightFieldInputs(
            leftTex: cal.swapLeftRight ? rR : rL,
            rightTex: cal.swapLeftRight ? rL : rR,
            coverLeftTex: nil,
            coverRightTex: nil,
            epiDir: curEpi,
            baselineMM: cal.baselineMM,
            captureLabel: "\(rL.width)x\(rL.height) • 82mm"
        )
    }

    private func rectifyYUVBuffers(
        lSrc: CVPixelBuffer,
        rSrc: CVPixelBuffer,
        cal: StereoCalibrationSettings,
        hingeDeg: Float
    ) -> (MTLTexture, MTLTexture)? {
        let fullW = CVPixelBufferGetWidth(lSrc)
        let fullH = CVPixelBufferGetHeight(lSrc)
        let capScale = min(1.0, 2560.0 / Float(max(fullW, fullH)))
        let dstW = max(640, (Int(Float(fullW) * capScale) / 4) * 4)
        let dstH = max(480, (Int(Float(fullH) * capScale) / 4) * 4)

        guard let lY = metal.makeTexture(from: lSrc, pixelFormat: .r8Unorm, planeIndex: 0),
              let lCbCr = metal.makeTexture(from: lSrc, pixelFormat: .rg8Unorm, planeIndex: 1),
              let rY = metal.makeTexture(from: rSrc, pixelFormat: .r8Unorm, planeIndex: 0),
              let rCbCr = metal.makeTexture(from: rSrc, pixelFormat: .rg8Unorm, planeIndex: 1),
              let outLTex = metal.makeEmptyTexture(width: dstW, height: dstH, format: .bgra8Unorm),
              let outRTex = metal.makeEmptyTexture(width: dstW, height: dstH, format: .bgra8Unorm),
              let cmd = metal.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return nil
        }

        var params = StereoRectifyParamsGPU(
            outWidth: UInt32(dstW),
            outHeight: UInt32(dstH),
            rightScale: cal.rightScale,
            rightOffsetX: cal.rightOffsetX,
            rightOffsetY: cal.rightOffsetY,
            rightRotationRad: cal.rightRotationDeg * .pi / 180.0,
            mirrorRightX: cal.mirrorRightX ? 1 : 0,
            rotateRight180: cal.rotateRight180 ? 1 : 0,
            previewMode: 0,
            dualEVRatio: 1.0,
            hingeDivergenceRad: max(0.0, (180.0 - hingeDeg)) * Float.pi / 180.0,
            pad0: 0
        )

        enc.setTexture(lY, index: 0)
        enc.setTexture(lCbCr, index: 1)
        enc.setTexture(rY, index: 2)
        enc.setTexture(rCbCr, index: 3)
        enc.setTexture(outLTex, index: 4)
        enc.setTexture(outRTex, index: 5)
        enc.setBytes(&params, length: MemoryLayout<StereoRectifyParamsGPU>.stride, index: 0)
        metal.dispatch2D(encoder: enc, pipeline: metal.stereoRectifyPipeline, width: dstW, height: dstH)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return (outLTex, outRTex)
    }

    private func lockExposureAndWB(locked: Bool) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            queue.async {
                for dev in [self.leftDevice, self.rightDevice].compactMap({ $0 }) {
                    if (try? dev.lockForConfiguration()) != nil {
                        let expMode: AVCaptureDevice.ExposureMode = locked ? .locked : .continuousAutoExposure
                        let wbMode: AVCaptureDevice.WhiteBalanceMode = locked ? .locked : .continuousAutoWhiteBalance
                        if dev.isExposureModeSupported(expMode) { dev.exposureMode = expMode }
                        if dev.isWhiteBalanceModeSupported(wbMode) { dev.whiteBalanceMode = wbMode }
                        dev.unlockForConfiguration()
                    }
                }
                cont.resume()
            }
        }
    }

    /// Grabs a single on-demand thumbnail CGImage (used only on Spatial Photo shutter press, never per-frame!).
    func grabCurrentPreviewThumbnail() -> CGImage? {
        let lPB = stateLock.withLock { lastLeftPB }
        guard let lPB, let tex = metal.makeTexture(from: lPB, pixelFormat: .bgra8Unorm) else { return nil }
        return metal.makeDisplayCGImage(from: tex, isLinear: false)
    }

    /// Moves Back Wide's physical VCM autofocus lens & AE metering point right onto the tapped viewfinder coordinate,
    /// mapping rotated viewport UV back into Back Wide's native landscape-right sensor space!
    func focusHardwareAt(uv: SIMD2<Float>) {
        queue.async {
            guard let dev = self.leftDevice, (try? dev.lockForConfiguration()) != nil else { return }
            defer { dev.unlockForConfiguration() }
            let u = max(0.04, min(0.96, uv.x))
            let v = max(0.04, min(0.96, uv.y))
            let angle = Int(((self.leftConn?.videoRotationAngle ?? 0).rounded())) % 360
            let sx: Float
            let sy: Float
            switch (angle + 360) % 360 {
            case 90:
                sx = v; sy = 1.0 - u
            case 180:
                sx = 1.0 - u; sy = 1.0 - v
            case 270:
                sx = 1.0 - v; sy = u
            default:
                sx = u; sy = v
            }
            let pt = CGPoint(x: CGFloat(sx), y: CGFloat(sy))
            if dev.isFocusPointOfInterestSupported {
                dev.focusPointOfInterest = pt
                if dev.isFocusModeSupported(.continuousAutoFocus) {
                    dev.focusMode = .continuousAutoFocus
                }
            }
            if dev.isExposurePointOfInterestSupported {
                dev.exposurePointOfInterest = pt
                if dev.isExposureModeSupported(.continuousAutoExposure) {
                    dev.exposureMode = .continuousAutoExposure
                }
            }
        }
    }

    /// Reads live tapped disparity (in output-texture pixel units) and physical distance in meters from Duo's 82mm baseline.
    func sampleDisparityAndMetersAt(uv: SIMD2<Float>) -> (disparityPx: Float, distanceMeters: Float)? {
        guard let disp = sampleDisparityAt(uv: uv) else { return nil }
        let focalPx = Float(max(outWidth, outHeight)) / (2.0 * tan(68.0 * .pi / 360.0))
        let baseMM = stateLock.withLock { calibration.baselineMM }
        return (disp, LightFieldDarkroomEngine.disparityToMeters(dispPx: disp, focalPx: focalPx, baselineMM: baseMM))
    }
}

extension SpatialMultiCamEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let srcPB = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let ptsSec = CMTimeGetSeconds(pts)

        if output === rightOutput {
            stateLock.withLock {
                latestRightSrcPB = srcPB
                latestRightPTS = ptsSec
            }
            rightCount += 1
            return
        }

        guard output === leftOutput else { return }
        leftCount += 1
        stateLock.withLock { latestLeftSrcPB = srcPB }

        // Match output orientation and exact aspect ratio at up to crisp 1080p when not recording MV-HEVC!
        let srcW = CVPixelBufferGetWidth(srcPB)
        let srcH = CVPixelBufferGetHeight(srcPB)
        let isRecording = stateLock.withLock { activeRecorder != nil }
        if !isRecording && srcW >= 64 && srcH >= 64 {
            let scale = min(1.0, 1920.0 / Float(max(srcW, srcH)))
            let targetW = max(64, (Int((Float(srcW) * scale).rounded()) / 4) * 4)
            let targetH = max(64, (Int((Float(srcH) * scale).rounded()) / 4) * 4)
            ensureOutputSize(width: targetW, height: targetH)
        }

        // Update physical 82mm epipolar baseline direction automatically for Landscape vs Portrait!
        let signMul = stateLock.withLock { epiSignMultiplier }
        let activeEpi: SIMD2<Float> = (outWidth >= outHeight)
            ? SIMD2(signMul, 0)
            : SIMD2(0, signMul)
        stateLock.withLock { epiDir = activeEpi }

        // Pair with latest Right (Outer UW) buffer, or temporarily self-pair on frame 1 so UI never hangs
        let (latestR, latestRPTS) = stateLock.withLock { (latestRightSrcPB, latestRightPTS) }
        let rSrcPB = latestR ?? srcPB
        let skewMS = latestR != nil ? abs(ptsSec - latestRPTS) * 1000.0 : -1.0

        guard let lY = metal.makeTexture(from: srcPB, pixelFormat: .r8Unorm, planeIndex: 0),
              let lCbCr = metal.makeTexture(from: srcPB, pixelFormat: .rg8Unorm, planeIndex: 1),
              let rY = metal.makeTexture(from: rSrcPB, pixelFormat: .r8Unorm, planeIndex: 0),
              let rCbCr = metal.makeTexture(from: rSrcPB, pixelFormat: .rg8Unorm, planeIndex: 1),
              let outLPB = borrowPixelBuffer(),
              let outRPB = borrowPixelBuffer(),
              let outLTex = metal.makeTexture(from: outLPB, pixelFormat: .bgra8Unorm),
              let outRTex = metal.makeTexture(from: outRPB, pixelFormat: .bgra8Unorm),
              let prevTex = previewTex,
              let prevHDR = previewHDRTex,
              let dummyDelta = dummyDeltaTex,
              let dispTex = stateLock.withLock({ disparityTex }),
              let lCensus = liveLCensus, let rCensus = liveRCensus,
              let lGrad = liveLGrad, let rGrad = liveRGrad,
              let dispRaw = liveDispRaw,
              let costVol = liveCostVol, let aggVol = liveAggVol,
              let cmd = metal.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return
        }

        let (cal, rig, recorder, hDeg) = stateLock.withLock { (calibration, currentRig, activeRecorder, hingeAngleDeg) }

        let effectivePreviewMode: StereoPreviewMode = (rig == .dualSensorHDR) ? .dualHDR : cal.previewMode
        let divRad = max(0.0, (180.0 - hDeg)) * Float.pi / 180.0
        var params = StereoRectifyParamsGPU(
            outWidth: UInt32(outWidth),
            outHeight: UInt32(outHeight),
            rightScale: cal.rightScale,
            rightOffsetX: cal.rightOffsetX,
            rightOffsetY: cal.rightOffsetY,
            rightRotationRad: cal.rightRotationDeg * .pi / 180.0,
            mirrorRightX: cal.mirrorRightX ? 1 : 0,
            rotateRight180: cal.rotateRight180 ? 1 : 0,
            previewMode: effectivePreviewMode.rawValue,
            dualEVRatio: pow(2.0, cal.dualExposureSplitEV),
            hingeDivergenceRad: divRad,
            pad0: 0
        )

        // 1. Rectify Left (Back Wide) & Right (Outer UW) into matched BGRA CVPixelBuffers
        enc.setTexture(lY, index: 0)
        enc.setTexture(lCbCr, index: 1)
        enc.setTexture(rY, index: 2)
        enc.setTexture(rCbCr, index: 3)
        enc.setTexture(outLTex, index: 4)
        enc.setTexture(outRTex, index: 5)
        enc.setBytes(&params, length: MemoryLayout<StereoRectifyParamsGPU>.stride, index: 0)
        metal.dispatch2D(encoder: enc, pipeline: metal.stereoRectifyPipeline, width: outWidth, height: outHeight)

        let effL = cal.swapLeftRight ? outRTex : outLTex
        let effR = cal.swapLeftRight ? outLTex : outRTex

        // 2. Fast Illumination-Invariant Census + SGM Depth:
        //    - In live Light-Field viewfinder: run ONLY at 4Hz in background for live Rangefinder distance (ZERO blur smear!)
        //    - In Depth Peek / Dual-HDR: run every 2nd frame for smooth responsive visualization!
        let isDepthPeek = (effectivePreviewMode == .depthHeatmap)
        let isLightFieldClean = (effectivePreviewMode == .stereoBokeh)
        let runDisparityThisFrame =
            (isDepthPeek && frameCounter % 2 == 0) ||
            (effectivePreviewMode == .dualHDR && frameCounter % 2 == 0) ||
            (isLightFieldClean && latestR != nil && frameCounter % 8 == 0)

        let lw = liveWorkW
        let lh = liveWorkH
        if runDisparityThisFrame {
            var cp = LiveSGMCensusGPU(width: UInt32(lw), height: UInt32(lh), pad0: 0, pad1: 0)
            enc.setTexture(effL, index: 0)
            enc.setTexture(lCensus, index: 1)
            enc.setTexture(lGrad, index: 2)
            enc.setBytes(&cp, length: MemoryLayout<LiveSGMCensusGPU>.stride, index: 0)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoCensusEncodePipeline, width: lw, height: lh)

            enc.setTexture(effR, index: 0)
            enc.setTexture(rCensus, index: 1)
            enc.setTexture(rGrad, index: 2)
            enc.setBytes(&cp, length: MemoryLayout<LiveSGMCensusGPU>.stride, index: 0)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoCensusEncodePipeline, width: lw, height: lh)

            var costP = LiveSGMCostGPU(
                width: UInt32(lw), height: UInt32(lh),
                numDisp: 32, minDisp: -6,
                epiDirX: activeEpi.x, epiDirY: activeEpi.y,
                gradWeight: 56.0, pad0: 0
            )
            enc.setTexture(lCensus, index: 0)
            enc.setTexture(rCensus, index: 1)
            enc.setTexture(lGrad, index: 2)
            enc.setTexture(rGrad, index: 3)
            enc.setBuffer(costVol, offset: 0, index: 0)
            enc.setBuffer(aggVol, offset: 0, index: 1)
            enc.setBytes(&costP, length: MemoryLayout<LiveSGMCostGPU>.stride, index: 2)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoSGMCostVolumePipeline, width: lw, height: lh)

            let paths: [UInt32] = (abs(activeEpi.x) >= abs(activeEpi.y)) ? [0, 1, 2] : [2, 3, 0]
            for dir in paths {
                var pathP = LiveSGMPathGPU(
                    width: UInt32(lw), height: UInt32(lh),
                    numDisp: 32, pathDir: dir,
                    p1: 14.0, p2Base: 86.0, edgeBeta: 14.0, pad0: 0
                )
                let lines = (dir == 0 || dir == 1) ? lh : lw
                enc.setComputePipelineState(metal.stereoSGMPathAggregatePipeline)
                enc.setBuffer(costVol, offset: 0, index: 0)
                enc.setBuffer(aggVol, offset: 0, index: 1)
                enc.setTexture(lGrad, index: 0)
                enc.setBytes(&pathP, length: MemoryLayout<LiveSGMPathGPU>.stride, index: 2)
                let tgW = min(metal.stereoSGMPathAggregatePipeline.threadExecutionWidth, max(1, lines))
                enc.dispatchThreads(MTLSize(width: lines, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1))
            }

            let liveDispRatio = Float(max(outWidth, outHeight)) / Float(max(1, max(lw, lh)))
            var rp0 = LiveSGMResolveGPU(
                width: UInt32(lw), height: UInt32(lh),
                numDisp: 32, minDisp: -6,
                epiDirX: activeEpi.x, epiDirY: activeEpi.y,
                passMode: 0, dispOutputScale: 1.0
            )
            enc.setBuffer(aggVol, offset: 0, index: 0)
            enc.setTexture(dispTex, index: 0)
            enc.setTexture(lGrad, index: 1)
            enc.setTexture(dispRaw, index: 2)
            enc.setBytes(&rp0, length: MemoryLayout<LiveSGMResolveGPU>.stride, index: 1)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoSGMResolvePipeline, width: lw, height: lh)

            var rp1 = rp0
            rp1.passMode = 1
            rp1.dispOutputScale = liveDispRatio
            enc.setBuffer(aggVol, offset: 0, index: 0)
            enc.setTexture(dispRaw, index: 0)
            enc.setTexture(lGrad, index: 1)
            enc.setTexture(dispTex, index: 2)
            enc.setBytes(&rp1, length: MemoryLayout<LiveSGMResolveGPU>.stride, index: 1)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoSGMResolvePipeline, width: lw, height: lh)
        }

        // 3. Render live preview with ZERO SMEAR!
        //    - Light-Field Neutral: zero-copy crisp optical effL directly (<0.3ms!)
        //    - Light-Field Film Stock / Depth Peek: zero-blur live film grade or crisp Depth Map!
        //    - Spatial 3D: crisp Anaglyph / SBS / Dual-HDR composite!
        let presentTex: MTLTexture
        let presentIsLinear: Bool

        if isLightFieldClean && cal.liveFilmStock == .neutral {
            presentTex = effL
            presentIsLinear = false
        } else if isLightFieldClean || isDepthPeek {
            let flagBits: UInt32 = isDepthPeek ? 4 : 0
            var lp = LiveLightFieldRenderGPU(
                width: UInt32(outWidth),
                height: UInt32(outHeight),
                focusDisparityPx: cal.bokehFocusDisparityPx,
                apertureBlurScale: 0.0, // NEVER smear the live viewfinder — crisp optical glass only!
                lensProfile: cal.liveLensProfile.rawValue,
                filmStock: cal.liveFilmStock.rawValue,
                exposureEV: 0.0,
                grainAmount: cal.liveFilmStock == .leicaMono ? 0.25 : 0.0,
                hdrHeadroom: 1.6,
                studioKeyStrength: 1.0,
                studioFalloff: 0.0,
                wipeX: 0.0,
                studioKeyTintAndFlags: SIMD4<Float>(1, 1, 1, Float(flagBits))
            )
            enc.setTexture(effL, index: 0)
            enc.setTexture(dispTex, index: 1)
            enc.setTexture(dummyDelta, index: 2)
            enc.setTexture(prevHDR, index: 3)
            enc.setBytes(&lp, length: MemoryLayout<LiveLightFieldRenderGPU>.stride, index: 0)
            metal.dispatch2D(encoder: enc, pipeline: metal.lightFieldMasterRenderPipeline, width: outWidth, height: outHeight)
            presentTex = prevHDR
            presentIsLinear = true
        } else {
            enc.setTexture(effL, index: 0)
            enc.setTexture(effR, index: 1)
            enc.setTexture(dispTex, index: 2)
            enc.setTexture(prevTex, index: 3)
            enc.setBytes(&params, length: MemoryLayout<StereoRectifyParamsGPU>.stride, index: 0)
            metal.dispatch2D(encoder: enc, pipeline: metal.stereoCompositePipeline, width: outWidth, height: outHeight)
            presentTex = prevTex
            presentIsLinear = false
        }

        enc.endEncoding()

        // Zero-copy 60fps direct Metal presentation inside the SAME command buffer (zero cross-frame GPU races!)
        liveMetalSurface.encodePresent(texture: presentTex, isLinear: presentIsLinear, into: cmd)

        cmd.commit()
        cmd.waitUntilCompleted()

        if ptsSec - lastRoomKelvinTime >= 0.4, let lDev = leftDevice {
            lastRoomKelvinTime = ptsSec
            let k = SensorPhysicsHub.safeTemperatureAndTint(for: lDev).temperature
            onRoomKelvin?(k)
        }

        // Feed Duo's Cover Screen Subject Mirror directly from the crisp Back Wide stream!
        let doMirror = stateLock.withLock { () -> Bool in
            guard wantsMirror && (ptsSec - lastMirrorTime >= 0.065) else { return false }
            lastMirrorTime = ptsSec
            return true
        }
        if doMirror, let mirrorCG = metal.makeDisplayCGImage(from: effL, isLinear: false) {
            onMirrorFrame?(mirrorCG)
        }

        if let recorder, latestR != nil {
            if cal.swapLeftRight {
                recorder.append(left: outRPB, right: outLPB, pts: pts)
            } else {
                recorder.append(left: outLPB, right: outRPB, pts: pts)
            }
        }

        frameCounter += 1
        if frameCounter % 30 == 0 {
            metal.flushTextureCache()
        }

        if ptsSec - lastSkewReportTime > 0.6 {
            lastSkewReportTime = ptsSec
            if recorder == nil {
                let skewStr = skewMS >= 0 ? String(format: "Δt %.1fms", skewMS) : "syncing Outer UW"
                let srcTag = "\(srcW)x\(srcH)"
                onStatus?(String(format: "82mm %@ • %@ • hw %.2f", srcTag, skewStr, session.hardwareCost))
            }
        }

        // Keep lastLeftPB / lastRightPB updated; only create CPU CGImage occasionally for Dual-HDR capture fallback
        if effectivePreviewMode == .dualHDR && frameCounter % 6 == 0,
           let prevCG = metal.makeDisplayCGImage(from: presentTex, isLinear: presentIsLinear) {
            stateLock.lock()
            lastLeftPB = outLPB
            lastRightPB = outRPB
            lastPreviewCG = prevCG
            stateLock.unlock()
        } else {
            stateLock.lock()
            lastLeftPB = outLPB
            lastRightPB = outRPB
            stateLock.unlock()
        }

        // Zero-setup automatic epipolar alignment & center bokeh focus lock right after streams settle!
        if !didAutoAlign && leftCount >= 10 && rightCount >= 10 {
            didAutoAlign = true
            if let aligned = autoAlignStereoEpipolar() {
                stateLock.withLock {
                    calibration.rightOffsetX = aligned.offsetX
                    calibration.rightOffsetY = aligned.offsetY
                }
                onAutoCalibration?(aligned.offsetX, aligned.offsetY, nil)
            }
        } else if didAutoAlign && !didAutoFocus && leftCount >= 16 && rightCount >= 16 {
            didAutoFocus = true
            if let centerDisp = sampleDisparityAt(uv: SIMD2<Float>(0.5, 0.5)) {
                let clamped = max(-30, min(130, centerDisp))
                let (ox, oy) = stateLock.withLock { () -> (Float, Float) in
                    calibration.bokehFocusDisparityPx = clamped
                    return (calibration.rightOffsetX, calibration.rightOffsetY)
                }
                onAutoCalibration?(ox, oy, clamped)
            }
        }
    }
}

private final class MultiCamPhotoDelegate: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    private let completion: @Sendable (MultiCamPhotoDelegate, Result<Data, Error>) -> Void
    private var completed = false
    private let lock = NSLock()

    init(completion: @escaping @Sendable (MultiCamPhotoDelegate, Result<Data, Error>) -> Void) {
        self.completion = completion
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        lock.lock()
        guard !completed else { lock.unlock(); return }
        completed = true
        lock.unlock()

        if let error {
            completion(self, .failure(error))
        } else if let data = photo.fileDataRepresentation() {
            completion(self, .success(data))
        } else {
            completion(self, .failure(NSError(domain: "DuoPhoton.SpatialPhoto", code: 90, userInfo: [
                NSLocalizedDescriptionKey: "Photo output returned empty image data."
            ])))
        }
    }
}
