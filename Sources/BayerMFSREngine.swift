@preconcurrency import AVFoundation
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import simd

enum BayerLensChoice: String, CaseIterable, Identifiable, Sendable {
    case backWide = "Wide 26mm (bgg4)"
    case backUltraWide = "Macro UW 13mm (rgg4)"
    case outerUltraWide = "Outer UW 23mm (rgg4)"

    var id: String { rawValue }

    var deviceType: AVCaptureDevice.DeviceType {
        switch self {
        case .backWide: return .builtInWideAngleCamera
        case .backUltraWide: return .builtInUltraWideCamera
        case .outerUltraWide: return .builtInOuterUltraWideCamera
        }
    }

    var position: AVCaptureDevice.Position {
        switch self {
        case .backWide, .backUltraWide: return .back
        case .outerUltraWide: return .front
        }
    }
}

struct OpticalLookSettings: Sendable, Equatable {
    var exposureEV: Float = 0.0
    var highlightShoulder: Float = 0.55
    var shadowToe: Float = 0.25
    var opticalDeconv: Float = 0.35
    var halationAmount: Float = 0.20
    var grainAmount: Float = 0.15
    var hdrHeadroom: Float = 3.5
    var zeroVelocityShutter: Bool = false
    var bracketFrameCount: Int = 4
    var filmStock: OpticalFilmStock = .neutral
    var codec: HDRStillCodec = .jxlGainMap
    var quality: Double = 0.90
}

struct BayerCaptureTelemetry: Sendable {
    let lensName: String
    let frameCount: Int
    let rawResolution: String
    let outputResolution: String
    let gpuMergeMS: Double
    let totalRawMB: Double
    let exportResult: ExportResult
    let previewImage: CGImage
    let releaseNote: String
}

private struct TileAlignParamsGPU {
    var rawWidth: UInt32
    var rawHeight: UInt32
    var tileGridW: UInt32
    var tileGridH: UInt32
}

private struct LinearBurstParamsGPU {
    var width: UInt32
    var height: UInt32
    var tileGridW: UInt32
    var tileGridH: UInt32
    var motionThreshold: Float
    var pad0: Float
    var pad1: Float
    var pad2: Float
}

private struct LinearFilmDevelopParamsGPU {
    var width: UInt32
    var height: UInt32
    var filmStock: UInt32
    var exposureMultiplier: Float
    var highlightShoulder: Float
    var shadowToe: Float
    var opticalDeconv: Float
    var halationAmount: Float
    var grainAmount: Float
    var hdrHeadroom: Float
    var pad0: Float
    var pad1: Float
}

private struct SendablePixelBuffer: @unchecked Sendable {
    let buffer: CVPixelBuffer
}

private struct CapturedBayerFrame: @unchecked Sendable {
    let pixelBuffer: CVPixelBuffer
    let dngData: Data?
    let metadata: [String: Any]
    let rawByteCount: Int
}

/// Captures 14-bit Bayer RAW brackets, decodes them in zero-boost pure-linear Display P3 via `CIRAWFilter`,
/// aligns and stacks the burst on GPU, and develops optical film stocks into 12-bit HDR JPEG XL.
final class BayerMFSREngine: NSObject, @unchecked Sendable {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "swift.ide.DuoPhoton.bayer", qos: .userInitiated)
    private let metal = MetalContext.shared

    private(set) var activeDevice: AVCaptureDevice?
    private var photoOutput = AVCapturePhotoOutput()
    private var videoOutput = AVCaptureVideoDataOutput()
    private var videoConn: AVCaptureConnection?
    private var rotCoord: AVCaptureDevice.RotationCoordinator?
    private var rotObservation: NSKeyValueObservation?

    private let frameLock = NSLock()
    private var wantsMirror: Bool = false
    private var lastMirrorTime: CFTimeInterval = 0
    private var isCollectingRefFrame: Bool = false
    private var refFrameContinuation: CheckedContinuation<SendablePixelBuffer?, Never>?

    private var lastLinearStackTex: MTLTexture?
    private var lastRawMetadata: [String: Any]?
    private var lastLensName: String = ""
    private var lastRawPixelSize: String = ""
    private var lastFrameCount: Int = 0
    private var lastTotalRawMB: Double = 0
    private(set) var lastNormalRefCG: CGImage?

    private var activeBracketDelegate: BayerBracketCollector?
    private var lastMeterPublishTime: CFTimeInterval = 0

    var onTelemetryUpdate: (@Sendable (String) -> Void)?
    var onPhotometricMeter: (@Sendable (PhotometricMeter) -> Void)?
    var onMirrorFrame: (@Sendable (CGImage, Float) -> Void)?

    var hasCachedLinearCapture: Bool {
        lastLinearStackTex != nil
    }

    func setMirrorEnabled(_ enabled: Bool) {
        frameLock.lock()
        wantsMirror = enabled
        frameLock.unlock()
    }

    func start(lens: BayerLensChoice) async throws -> (minFocusMM: Int, supportsManualFocus: Bool, supportsOISBracket: Bool, supportsConstantColor: Bool, rawFormatFourCC: String) {
        let info = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<(Int, Bool, Bool, Bool, String), Error>) in
            queue.async {
                do {
                    let info = try self.configureSync(lens: lens)
                    continuation.resume(returning: info)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
        await installVideoRotationCoordinator()
        return info
    }

    func stop() async {
        await clearVideoRotationCoordinator()
        await withCheckedContinuation { continuation in
            queue.async {
                if self.session.isRunning {
                    self.session.stopRunning()
                }
                self.videoConn = nil
                var strayCont: CheckedContinuation<SendablePixelBuffer?, Never>?
                self.frameLock.lock()
                self.isCollectingRefFrame = false
                strayCont = self.refFrameContinuation
                self.refFrameContinuation = nil
                self.frameLock.unlock()
                strayCont?.resume(returning: nil)
                continuation.resume()
            }
        }
    }

    @MainActor
    private func installVideoRotationCoordinator() {
        clearVideoRotationCoordinator()
        guard let dev = activeDevice, let conn = videoConn else { return }
        let coord = AVCaptureDevice.RotationCoordinator(device: dev, previewLayer: nil)
        rotCoord = coord
        let applyAngle: @Sendable (CGFloat) -> Void = { [weak self] angle in
            self?.queue.async {
                if conn.isVideoRotationAngleSupported(angle) {
                    conn.videoRotationAngle = angle
                }
            }
        }
        applyAngle(coord.videoRotationAngleForHorizonLevelCapture)
        rotObservation = coord.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { c, _ in
            applyAngle(c.videoRotationAngleForHorizonLevelCapture)
        }
    }

    @MainActor
    private func clearVideoRotationCoordinator() {
        rotObservation?.invalidate()
        rotObservation = nil
        rotCoord = nil
    }

    private func configureSync(lens: BayerLensChoice) throws -> (Int, Bool, Bool, Bool, String) {
        if session.isRunning { session.stopRunning() }
        session.beginConfiguration()
        for inp in session.inputs { session.removeInput(inp) }
        for out in session.outputs { session.removeOutput(out) }

        if session.canSetSessionPreset(.photo) {
            session.sessionPreset = .photo
        }

        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [lens.deviceType],
            mediaType: .video,
            position: lens.position
        )
        guard let device = discovery.devices.first else {
            session.commitConfiguration()
            throw NSError(domain: "DuoPhoton.Bayer", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Camera \(lens.rawValue) unavailable."
            ])
        }

        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            session.commitConfiguration()
            throw NSError(domain: "DuoPhoton.Bayer", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Cannot attach \(device.localizedName)."
            ])
        }
        session.addInput(input)

        let pOut = AVCapturePhotoOutput()
        guard session.canAddOutput(pOut) else {
            session.commitConfiguration()
            throw NSError(domain: "DuoPhoton.Bayer", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Cannot attach AVCapturePhotoOutput."
            ])
        }
        session.addOutput(pOut)

        let vOut = AVCaptureVideoDataOutput()
        vOut.alwaysDiscardsLateVideoFrames = true
        vOut.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        vOut.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(vOut) {
            session.addOutput(vOut)
        }

        session.commitConfiguration()
        self.videoConn = vOut.connection(with: .video)
        session.startRunning()

        self.activeDevice = device
        self.photoOutput = pOut
        self.videoOutput = vOut

        let rawPF = pOut.availableRawPhotoPixelFormatTypes.first {
            AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        }
        let fourCC = rawPF.map(Self.fourCC) ?? "none"
        return (
            device.minimumFocusDistance,
            device.isLockingFocusWithCustomLensPositionSupported,
            pOut.isLensStabilizationDuringBracketedCaptureSupported,
            pOut.isConstantColorSupported,
            fourCC
        )
    }

    /// Captures an OIS-stabilized 14-bit Bayer RAW burst, stacks frames in pure-linear Display P3, and develops HDR JXL.
    func captureBayerMFSR(settings: OpticalLookSettings) async throws -> BayerCaptureTelemetry {
        var releaseNote = "Zero-Boost P3"

        if settings.zeroVelocityShutter {
            onTelemetryUpdate?("Gyro Gate: waiting for zero-velocity tremor minimum...")
            let gate = await SensorPhysicsHub.shared.waitForZeroVelocityShutter(
                maxWaitMS: 700,
                thresholdRadPerSec: 0.052
            )
            let tag = String(format: "ZeroVel %.3frad/s (%.0fms)", gate.omegaAtRelease, gate.waitedMS)
            releaseNote = "\(releaseNote) • \(tag)"
            onTelemetryUpdate?("Fired at \(tag)")
        }

        // Snapshot a standard-ISP video frame for before/after comparison in the RAW darkroom
        if let refPB = await grabNextVideoFrame(), let refTex = convertYUVPixelBufferToBGRA(refPB) {
            self.lastNormalRefCG = metal.makeDisplayCGImage(from: refTex)
        }

        let frames: [CapturedBayerFrame] = try await withCheckedThrowingContinuation { continuation in
            queue.async { [weak self] in
                guard let self, let device = self.activeDevice else {
                    continuation.resume(throwing: NSError(domain: "DuoPhoton.Bayer", code: 10, userInfo: [
                        NSLocalizedDescriptionKey: "Camera not active."
                    ]))
                    return
                }
                guard let rawPF = self.photoOutput.availableRawPhotoPixelFormatTypes.first(where: {
                    AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
                }) else {
                    continuation.resume(throwing: NSError(domain: "DuoPhoton.Bayer", code: 11, userInfo: [
                        NSLocalizedDescriptionKey: "No 14-bit Bayer RAW format available on \(device.localizedName)."
                    ]))
                    return
                }

                let maxBracket = max(1, min(settings.bracketFrameCount, self.photoOutput.maxBracketedCapturePhotoCount))
                let baseDur = max(device.activeFormat.minExposureDuration.seconds,
                                  min(device.activeFormat.maxExposureDuration.seconds, device.exposureDuration.seconds))
                let baseISO = max(device.activeFormat.minISO, min(device.activeFormat.maxISO, device.iso))
                let maxDurCap = min(0.25, device.activeFormat.maxExposureDuration.seconds)

                let targetDur = min(maxDurCap, max(device.activeFormat.minExposureDuration.seconds, baseDur))
                let cmDur = CMTimeMaximum(
                    device.activeFormat.minExposureDuration,
                    CMTimeMinimum(device.activeFormat.maxExposureDuration, CMTimeMakeWithSeconds(targetDur, preferredTimescale: 1_000_000_000))
                )
                let clampedISO = max(device.activeFormat.minISO, min(device.activeFormat.maxISO, baseISO))
                let manual = AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: cmDur,
                    iso: clampedISO
                )
                let bracketedSettings: [AVCaptureBracketedStillImageSettings] = Array(repeating: manual, count: maxBracket)

                // Bayer RAW requires 1.0x optical zoom and `.speed` prioritization
                if device.videoZoomFactor != 1.0, (try? device.lockForConfiguration()) != nil {
                    device.videoZoomFactor = 1.0
                    device.unlockForConfiguration()
                }

                let photoSettings = AVCapturePhotoBracketSettings(
                    rawPixelFormatType: rawPF,
                    processedFormat: nil,
                    bracketedSettings: bracketedSettings
                )
                photoSettings.photoQualityPrioritization = .speed
                if self.photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
                    photoSettings.isLensStabilizationEnabled = true
                }

                let collector = BayerBracketCollector(
                    expectedCount: bracketedSettings.count,
                    onProgress: { [weak self] msg in self?.onTelemetryUpdate?(msg) },
                    onComplete: { [weak self] result in
                        self?.activeBracketDelegate = nil
                        continuation.resume(with: result)
                    }
                )
                self.activeBracketDelegate = collector
                self.onTelemetryUpdate?("Capturing \(bracketedSettings.count)x 14-bit Bayer RAW (\(Self.fourCC(rawPF)))...")
                self.photoOutput.capturePhoto(with: photoSettings, delegate: collector)
            }
        }

        return try await processAndExportBayerBurst(frames: frames, settings: settings, releaseNote: releaseNote)
    }

    func redevelopLastCapture(settings: OpticalLookSettings, saveToPhotos: Bool) async throws -> BayerCaptureTelemetry {
        try await developCachedAccumulator(settings: settings, mergeMS: 0, saveToPhotos: saveToPhotos, releaseNote: "Redevelop")
    }

    private func processAndExportBayerBurst(
        frames: [CapturedBayerFrame],
        settings: OpticalLookSettings,
        releaseNote: String
    ) async throws -> BayerCaptureTelemetry {
        guard let first = frames.first else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 20, userInfo: [
                NSLocalizedDescriptionKey: "No Bayer frames captured."
            ])
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let rawW = CVPixelBufferGetWidth(first.pixelBuffer)
        let rawH = CVPixelBufferGetHeight(first.pixelBuffer)

        let captureAngle: CGFloat = await MainActor.run {
            guard let dev = self.activeDevice else { return 90 }
            let coord = AVCaptureDevice.RotationCoordinator(device: dev, previewLayer: nil)
            return coord.videoRotationAngleForHorizonLevelCapture
        }
        let cgOrientation = Self.cgOrientation(forRotationAngle: captureAngle)

        guard let csExtLin = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 21, userInfo: [
                NSLocalizedDescriptionKey: "Extended Linear Display P3 unavailable."
            ])
        }

        var accumRGB: MTLTexture?
        var frameLinTex: MTLTexture?
        var refLuma: MTLTexture?
        var curLuma: MTLTexture?
        var shiftBuf: MTLBuffer?
        var outW = 0
        var outH = 0
        var halfW = 0
        var halfH = 0
        var tileGridW = 1
        var tileGridH = 1
        var decodedCount = 0

        onTelemetryUpdate?("Decoding \(frames.count)x 14-bit DNG in Pure Linear P3 (CIRAWFilter)...")

        for frame in frames {
            guard let dngData = frame.dngData,
                  let rawFilter = CIRAWFilter(imageData: dngData, identifierHint: nil) else {
                continue
            }

            // Disable Apple's tone curve, shadow boost, and sharpening so only exact factory calibration runs
            rawFilter.boostAmount = 0.0
            rawFilter.boostShadowAmount = 0.0
            if rawFilter.isLocalToneMapSupported { rawFilter.localToneMapAmount = 0.0 }
            if rawFilter.isSharpnessSupported { rawFilter.sharpnessAmount = 0.0 }
            if rawFilter.isLuminanceNoiseReductionSupported { rawFilter.luminanceNoiseReductionAmount = 0.0 }
            if rawFilter.isColorNoiseReductionSupported { rawFilter.colorNoiseReductionAmount = 0.25 }
            if rawFilter.isLensCorrectionSupported { rawFilter.isLensCorrectionEnabled = true }
            if rawFilter.isHighlightRecoverySupported { rawFilter.isHighlightRecoveryEnabled = true }
            rawFilter.isGamutMappingEnabled = true
            rawFilter.extendedDynamicRangeAmount = 2.0
            rawFilter.orientation = cgOrientation

            guard let ciRaw = rawFilter.outputImage else { continue }
            let ext = ciRaw.extent
            let fw = Int(ext.width.rounded())
            let fh = Int(ext.height.rounded())
            guard fw > 64, fh > 64 else { continue }

            if accumRGB == nil {
                outW = fw
                outH = fh
                halfW = max(1, outW >> 1)
                halfH = max(1, outH >> 1)
                tileGridW = max(1, (halfW + 15) / 16)
                tileGridH = max(1, (halfH + 15) / 16)

                guard let acc = metal.makeEmptyTexture(width: outW, height: outH, format: .rgba16Float),
                      let fTex = metal.makeEmptyTexture(width: outW, height: outH, format: .rgba16Float),
                      let rL = metal.makeEmptyTexture(width: halfW, height: halfH, format: .r16Float),
                      let cL = metal.makeEmptyTexture(width: halfW, height: halfH, format: .r16Float),
                      let sBuf = metal.device.makeBuffer(length: tileGridW * tileGridH * MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared) else {
                    throw NSError(domain: "DuoPhoton.Bayer", code: 22, userInfo: [
                        NSLocalizedDescriptionKey: "Failed to allocate linear HDR burst stack buffers."
                    ])
                }

                let rowBytes = outW * 8
                let zeroRow = Data(count: rowBytes)
                zeroRow.withUnsafeBytes { ptr in
                    guard let base = ptr.baseAddress else { return }
                    for y in 0..<outH {
                        acc.replace(region: MTLRegionMake2D(0, y, outW, 1), mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytes)
                    }
                }
                memset(sBuf.contents(), 0, tileGridW * tileGridH * MemoryLayout<SIMD2<Float>>.stride)

                accumRGB = acc
                frameLinTex = fTex
                refLuma = rL
                curLuma = cL
                shiftBuf = sBuf
            }

            guard fw == outW, fh == outH,
                  let acc = accumRGB,
                  let fTex = frameLinTex,
                  let rL = refLuma,
                  let cL = curLuma,
                  let sBuf = shiftBuf,
                  let cmd = metal.commandQueue.makeCommandBuffer() else { continue }

            // Flip vertically so Metal row 0 maps to image top for `makeHDRCGImage` / `makeDisplayCGImage`
            let shifted = ciRaw.transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
            let ciFlipped = shifted.transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(outH)))
            metal.ciContext.render(
                ciFlipped,
                to: fTex,
                commandBuffer: cmd,
                bounds: CGRect(x: 0, y: 0, width: outW, height: outH),
                colorSpace: csExtLin
            )

            guard let enc = cmd.makeComputeCommandEncoder() else {
                cmd.commit()
                await cmd.completed()
                continue
            }

            var bp = LinearBurstParamsGPU(
                width: UInt32(outW),
                height: UInt32(outH),
                tileGridW: UInt32(tileGridW),
                tileGridH: UInt32(tileGridH),
                motionThreshold: decodedCount == 0 ? 0.0 : 0.30,
                pad0: 0, pad1: 0, pad2: 0
            )

            let targetLuma = (decodedCount == 0) ? rL : cL
            enc.setTexture(fTex, index: 0)
            enc.setTexture(targetLuma, index: 1)
            enc.setBytes(&bp, length: MemoryLayout<LinearBurstParamsGPU>.stride, index: 0)
            metal.dispatch2D(encoder: enc, pipeline: metal.linearRGBToHalfLumaPipeline, width: halfW, height: halfH)

            if decodedCount > 0 {
                var alignP = TileAlignParamsGPU(
                    rawWidth: UInt32(outW),
                    rawHeight: UInt32(outH),
                    tileGridW: UInt32(tileGridW),
                    tileGridH: UInt32(tileGridH)
                )
                enc.setTexture(rL, index: 0)
                enc.setTexture(cL, index: 1)
                enc.setBuffer(sBuf, offset: 0, index: 0)
                enc.setBytes(&alignP, length: MemoryLayout<TileAlignParamsGPU>.stride, index: 1)
                metal.dispatch2D(encoder: enc, pipeline: metal.tileAlignPipeline, width: tileGridW, height: tileGridH)
            }

            enc.setTexture(fTex, index: 0)
            enc.setTexture(rL, index: 1)
            enc.setTexture(targetLuma, index: 2)
            enc.setTexture(acc, index: 3)
            enc.setBuffer(sBuf, offset: 0, index: 0)
            enc.setBytes(&bp, length: MemoryLayout<LinearBurstParamsGPU>.stride, index: 1)
            metal.dispatch2D(encoder: enc, pipeline: metal.linearBurstAccumPipeline, width: outW, height: outH)

            enc.endEncoding()
            cmd.commit()
            await cmd.completed()
            decodedCount += 1
        }

        guard let finalStack = accumRGB, decodedCount > 0 else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 23, userInfo: [
                NSLocalizedDescriptionKey: "CIRAWFilter could not decode captured 14-bit DNG frames."
            ])
        }

        self.lastLinearStackTex = finalStack
        self.lastRawMetadata = first.metadata
        self.lastLensName = activeDevice?.localizedName ?? "Bayer Camera"
        self.lastRawPixelSize = "\(rawW)x\(rawH)"
        self.lastFrameCount = decodedCount
        self.lastTotalRawMB = Double(frames.reduce(0) { $0 + ($1.dngData?.count ?? $1.rawByteCount) }) / 1_048_576.0

        let mergeMS = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        metal.flushTextureCache()

        let diagNote = String(format: "%dx Linear DNG • %.0fms • %@", decodedCount, mergeMS, releaseNote)
        return try await developCachedAccumulator(settings: settings, mergeMS: mergeMS, saveToPhotos: true, releaseNote: diagNote)
    }

    private func developCachedAccumulator(
        settings: OpticalLookSettings,
        mergeMS: Double,
        saveToPhotos: Bool,
        releaseNote: String
    ) async throws -> BayerCaptureTelemetry {
        guard let stackTex = lastLinearStackTex else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 25, userInfo: [
                NSLocalizedDescriptionKey: "No cached linear RAW capture."
            ])
        }
        let tDev = CFAbsoluteTimeGetCurrent()
        let outW = stackTex.width
        let outH = stackTex.height
        guard let outHDR = metal.makeEmptyTexture(width: outW, height: outH, format: .rgba16Float),
              let cmd = metal.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 26, userInfo: [
                NSLocalizedDescriptionKey: "Metal develop allocation failed."
            ])
        }

        var devParams = LinearFilmDevelopParamsGPU(
            width: UInt32(outW),
            height: UInt32(outH),
            filmStock: settings.filmStock.rawValue,
            exposureMultiplier: pow(2.0, settings.exposureEV),
            highlightShoulder: settings.highlightShoulder,
            shadowToe: settings.shadowToe,
            opticalDeconv: settings.opticalDeconv,
            halationAmount: settings.halationAmount,
            grainAmount: settings.grainAmount,
            hdrHeadroom: settings.hdrHeadroom,
            pad0: 0,
            pad1: 0
        )

        enc.setTexture(stackTex, index: 0)
        enc.setTexture(outHDR, index: 1)
        enc.setBytes(&devParams, length: MemoryLayout<LinearFilmDevelopParamsGPU>.stride, index: 0)
        metal.dispatch2D(encoder: enc, pipeline: metal.linearOpticalFilmDevelopPipeline, width: outW, height: outH)
        enc.endEncoding()
        cmd.commit()
        await cmd.completed()

        let devMS = (CFAbsoluteTimeGetCurrent() - tDev) * 1000.0
        onTelemetryUpdate?("Encoding \(settings.codec.rawValue)...")

        guard let hdrCG = metal.makeHDRCGImage(from: outHDR),
              let previewCG = metal.makeDisplayCGImage(from: outHDR, isLinear: true) else {
            throw NSError(domain: "DuoPhoton.Bayer", code: 27, userInfo: [
                NSLocalizedDescriptionKey: "Failed to build HDR CGImage from Metal texture."
            ])
        }

        let exportRes = try await MediaExportEngine.shared.exportHDRStill(
            cgImage: hdrCG,
            codec: settings.codec,
            quality: settings.quality,
            orientation: .up,
            metadata: lastRawMetadata,
            saveToPhotos: saveToPhotos
        )

        return BayerCaptureTelemetry(
            lensName: lastLensName,
            frameCount: lastFrameCount,
            rawResolution: lastRawPixelSize,
            outputResolution: "\(outW)x\(outH)",
            gpuMergeMS: mergeMS + devMS,
            totalRawMB: lastTotalRawMB,
            exportResult: exportRes,
            previewImage: previewCG,
            releaseNote: releaseNote
        )
    }

    private func grabNextVideoFrame() async -> CVPixelBuffer? {
        let maybePB: SendablePixelBuffer? = await withCheckedContinuation { cont in
            frameLock.lock()
            isCollectingRefFrame = true
            refFrameContinuation = cont
            frameLock.unlock()
        }
        return maybePB?.buffer
    }

    private func convertYUVPixelBufferToBGRA(_ pb: CVPixelBuffer) -> MTLTexture? {
        guard let yTex = metal.makeTexture(from: pb, pixelFormat: .r8Unorm, planeIndex: 0),
              let cbcrTex = metal.makeTexture(from: pb, pixelFormat: .rg8Unorm, planeIndex: 1),
              let dst = metal.makeEmptyTexture(width: yTex.width, height: yTex.height, format: .bgra8Unorm),
              let cmd = metal.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return nil
        }
        enc.setTexture(yTex, index: 0)
        enc.setTexture(cbcrTex, index: 1)
        enc.setTexture(dst, index: 2)
        metal.dispatch2D(encoder: enc, pipeline: metal.yuvToBGRAPipeline, width: yTex.width, height: yTex.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return dst
    }

    private static func cgOrientation(forRotationAngle angle: CGFloat) -> CGImagePropertyOrientation {
        let norm = (Int(angle.rounded()) % 360 + 360) % 360
        switch norm {
        case 90: return .right
        case 180: return .down
        case 270: return .left
        default: return .up
        }
    }

    private static func fourCC(_ code: OSType) -> String {
        let bytes: [UInt8] = [
            UInt8((code >> 24) & 0xFF),
            UInt8((code >> 16) & 0xFF),
            UInt8((code >> 8) & 0xFF),
            UInt8(code & 0xFF)
        ]
        return String(bytes: bytes, encoding: .ascii) ?? String(format: "0x%08X", code)
    }
}

extension BayerMFSREngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        frameLock.lock()
        let wants = isCollectingRefFrame
        let cont = refFrameContinuation
        if wants {
            isCollectingRefFrame = false
            refFrameContinuation = nil
        }
        frameLock.unlock()

        if wants, let cont {
            let wrapped = CMSampleBufferGetImageBuffer(sampleBuffer).map { SendablePixelBuffer(buffer: $0) }
            cont.resume(returning: wrapped)
        }

        let now = CFAbsoluteTimeGetCurrent()
        var doMirror = false
        frameLock.lock()
        if wantsMirror && now - lastMirrorTime >= 0.065 {
            lastMirrorTime = now
            doMirror = true
        }
        frameLock.unlock()

        if doMirror, let pb = CMSampleBufferGetImageBuffer(sampleBuffer), let dev = activeDevice {
            let ci = CIImage(cvPixelBuffer: pb)
            let scale = min(1.0, 540.0 / max(1.0, ci.extent.width))
            let scaled = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            if let cg = metal.ciContext.createCGImage(scaled, from: scaled.extent) {
                let k = SensorPhysicsHub.safeTemperatureAndTint(for: dev).temperature
                onMirrorFrame?(cg, k)
            }
        }

        if now - lastMeterPublishTime >= 0.20, let dev = activeDevice {
            lastMeterPublishTime = now
            let expSec = dev.exposureDuration.seconds
            let iso = dev.iso
            let aperture = dev.lensAperture
            SensorPhysicsHub.shared.updateCameraOptics(
                exposureSeconds: expSec,
                focalLengthPixels: dev.deviceType == .builtInUltraWideCamera ? 1616.0 : 3127.0
            )
            let meter = SensorPhysicsHub.computePhotometricMeter(aperture: aperture, exposureSeconds: expSec, iso: iso)
            onPhotometricMeter?(meter)
        }
    }
}

private final class BayerBracketCollector: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    let expectedCount: Int
    let onProgress: @Sendable (String) -> Void
    let onComplete: @Sendable (Result<[CapturedBayerFrame], Error>) -> Void

    private let lock = NSLock()
    private var collected: [CapturedBayerFrame] = []
    private var captureError: Error?

    init(
        expectedCount: Int,
        onProgress: @escaping @Sendable (String) -> Void,
        onComplete: @escaping @Sendable (Result<[CapturedBayerFrame], Error>) -> Void
    ) {
        self.expectedCount = expectedCount
        self.onProgress = onProgress
        self.onComplete = onComplete
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        lock.lock()
        defer { lock.unlock() }
        if let error {
            captureError = error
            return
        }
        guard let pb = photo.pixelBuffer else { return }
        let rawBytes = CVPixelBufferGetDataSize(pb)
        let dngData = photo.fileDataRepresentation()

        collected.append(CapturedBayerFrame(
            pixelBuffer: pb,
            dngData: dngData,
            metadata: photo.metadata,
            rawByteCount: rawBytes
        ))
        onProgress("Received 14-bit Bayer frame \(collected.count)/\(expectedCount)...")
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        lock.lock()
        let finalErr = error ?? captureError
        let frames = collected
        lock.unlock()

        if let finalErr, frames.isEmpty {
            onComplete(.failure(finalErr))
        } else {
            onComplete(.success(frames))
        }
    }
}
