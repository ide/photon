import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Photos
import UniformTypeIdentifiers
import VideoToolbox

struct ExportResult: Sendable {
    let url: URL
    let formatLabel: String
    let byteCount: Int
    let savedToPhotos: Bool
    let note: String?

    var sizeString: String {
        if byteCount >= 1_048_576 {
            return String(format: "%.2f MB", Double(byteCount) / 1_048_576.0)
        }
        return String(format: "%.0f KB", Double(byteCount) / 1024.0)
    }
}

enum HDRStillCodec: String, CaseIterable, Identifiable, Sendable {
    case jxlGainMap = "JXL + ISO GainMap"
    case jxlHDR = "JXL ISO HDR"
    case jxlLossless = "JXL Lossless"
    case heicGainMap = "HEIC + ISO GainMap"

    var id: String { rawValue }
}

final class MediaExportEngine: Sendable {
    static let shared = MediaExportEngine()

    private init() {}

    static let jpegXLType: UTType = UTType("public.jpeg-xl") ?? .heic

    static var isJXLEncodingSupported: Bool {
        let supported = (CGImageDestinationCopyTypeIdentifiers() as? [String]) ?? []
        return supported.contains("public.jpeg-xl")
    }

    /// Encodes an Extended Linear Display P3 HDR CGImage to JPEG XL or HEIC with ISO 21496-1 Gain Map / ISO HDR.
    func exportHDRStill(
        cgImage: CGImage,
        codec: HDRStillCodec,
        quality: Double = 0.90,
        orientation: CGImagePropertyOrientation = .right,
        metadata: [String: Any]? = nil,
        saveToPhotos: Bool = true
    ) async throws -> ExportResult {
        let wantsJXL = codec != .heicGainMap && Self.isJXLEncodingSupported
        let utType: UTType = wantsJXL ? Self.jpegXLType : .heic
        let ext = wantsJXL ? "jxl" : "heic"
        let filename = "DuoPhoton_\(timestampToken()).\(ext)"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(filename)

        var props: [CFString: Any] = [
            kCGImagePropertyOrientation: orientation.rawValue,
            kCGImageDestinationLossyCompressionQuality: codec == .jxlLossless ? 1.0 : quality
        ]

        switch codec {
        case .jxlGainMap, .heicGainMap:
            props[kCGImageDestinationEncodeRequest] = kCGImageDestinationEncodeToISOGainmap
        case .jxlHDR:
            props[kCGImageDestinationEncodeRequest] = kCGImageDestinationEncodeToISOHDR
        case .jxlLossless:
            props[kCGImageDestinationEncodeRequest] = kCGImageDestinationEncodeToISOHDR
        }

        if let exif = metadata?[kCGImagePropertyExifDictionary as String] {
            props[kCGImagePropertyExifDictionary] = exif
        }

        var actualLabel = wantsJXL ? codec.rawValue : "HEIC GainMap (fallback)"
        var wrote = writeImageDestination(url: url, utType: utType, cgImage: cgImage, properties: props)

        // If JXL + ISO GainMap fails on a specific pixel format, fall back cleanly to JXL ISO HDR, then HEIC GainMap
        if !wrote && wantsJXL {
            props[kCGImageDestinationEncodeRequest] = kCGImageDestinationEncodeToISOHDR
            actualLabel = "JXL ISO HDR"
            wrote = writeImageDestination(url: url, utType: Self.jpegXLType, cgImage: cgImage, properties: props)
        }
        if !wrote {
            let fallbackURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("DuoPhoton_\(timestampToken()).heic")
            props[kCGImageDestinationEncodeRequest] = kCGImageDestinationEncodeToISOGainmap
            actualLabel = "HEIC + ISO GainMap"
            wrote = writeImageDestination(url: fallbackURL, utType: .heic, cgImage: cgImage, properties: props)
            guard wrote else {
                throw NSError(domain: "DuoPhoton.Export", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "CGImageDestinationFinalize failed for both JXL and HEIC."
                ])
            }
            let size = fileSize(fallbackURL)
            let saved = saveToPhotos ? await saveImageFileToPhotos(fallbackURL) : false
            return ExportResult(url: fallbackURL, formatLabel: actualLabel, byteCount: size, savedToPhotos: saved, note: nil)
        }

        let size = fileSize(url)
        let saved = saveToPhotos ? await saveImageFileToPhotos(url) : false
        return ExportResult(url: url, formatLabel: actualLabel, byteCount: size, savedToPhotos: saved, note: nil)
    }

    /// Exports a genuine Apple Spatial Photo (Stereo Pair HEIC) readable natively by Photos & Vision Pro.
    func exportSpatialPhoto(
        leftImage: CGImage,
        rightImage: CGImage,
        baselineMM: Float,
        horizontalFOVDegrees: Float,
        disparityAdjustment: Float,
        saveToPhotos: Bool = true
    ) async throws -> ExportResult {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("DuoPhoton_Spatial_\(timestampToken()).heic")

        guard let dest = CGImageDestinationCreateWithURL(
            url as CFURL,
            UTType.heic.identifier as CFString,
            2,
            nil
        ) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to create Spatial HEIC destination."
            ])
        }

        let focalPx = Double(leftImage.width) / (2.0 * tan(Double(horizontalFOVDegrees) * .pi / 360.0))
        let intrinsics: [Double] = [
            focalPx, 0.0, Double(leftImage.width) * 0.5,
            0.0, focalPx, Double(leftImage.height) * 0.5,
            0.0, 0.0, 1.0
        ]
        let identityRotation: [Double] = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ]
        let dispAdj = Double(disparityAdjustment)
        let baselineMeters = Double(baselineMM) / 1000.0

        let leftGroup: [CFString: Any] = [
            kCGImagePropertyGroupIndex: 0,
            kCGImagePropertyGroupType: kCGImagePropertyGroupTypeStereoPair,
            kCGImagePropertyGroupImageIsLeftImage: true,
            kCGImagePropertyGroupImageDisparityAdjustment: dispAdj
        ]

        let rightGroup: [CFString: Any] = [
            kCGImagePropertyGroupIndex: 0,
            kCGImagePropertyGroupType: kCGImagePropertyGroupTypeStereoPair,
            kCGImagePropertyGroupImageIsRightImage: true,
            kCGImagePropertyGroupImageDisparityAdjustment: dispAdj
        ]

        let leftProps: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: 0.92,
            kCGImagePropertyGroups: leftGroup,
            kCGImagePropertyHEIFDictionary: [
                kIIOMetadata_CameraModelKey: [
                    kIIOCameraModel_ModelType: kIIOCameraModelType_SimplifiedPinhole,
                    kIIOCameraModel_Intrinsics: intrinsics
                ],
                kIIOMetadata_CameraExtrinsicsKey: [
                    kIIOCameraExtrinsics_CoordinateSystemID: 0,
                    kIIOCameraExtrinsics_Position: [0.0, 0.0, 0.0],
                    kIIOCameraExtrinsics_Rotation: identityRotation
                ]
            ]
        ]

        let rightProps: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: 0.92,
            kCGImagePropertyGroups: rightGroup,
            kCGImagePropertyHEIFDictionary: [
                kIIOMetadata_CameraModelKey: [
                    kIIOCameraModel_ModelType: kIIOCameraModelType_SimplifiedPinhole,
                    kIIOCameraModel_Intrinsics: intrinsics
                ],
                kIIOMetadata_CameraExtrinsicsKey: [
                    kIIOCameraExtrinsics_CoordinateSystemID: 0,
                    kIIOCameraExtrinsics_Position: [baselineMeters, 0.0, 0.0],
                    kIIOCameraExtrinsics_Rotation: identityRotation
                ]
            ]
        ]

        CGImageDestinationAddImage(dest, leftImage, leftProps as CFDictionary)
        CGImageDestinationAddImage(dest, rightImage, rightProps as CFDictionary)

        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "DuoPhoton.Spatial", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Failed to finalize Spatial Photo HEIC."
            ])
        }

        let size = fileSize(url)
        let saved = saveToPhotos ? await saveImageFileToPhotos(url) : false
        return ExportResult(
            url: url,
            formatLabel: String(format: "Spatial HEIC (%.0fmm IPD)", baselineMM),
            byteCount: size,
            savedToPhotos: saved,
            note: nil
        )
    }

    /// Exports a standard PNG/JXL still (e.g., 3D Normal Map, Diffuse Albedo, Relit scan, or High-Speed frame).
    func exportDisplayStill(
        cgImage: CGImage,
        prefix: String,
        asJXL: Bool = true,
        quality: Double = 0.92,
        orientation: CGImagePropertyOrientation = .up,
        saveToPhotos: Bool = true
    ) async throws -> ExportResult {
        let useJXL = asJXL && Self.isJXLEncodingSupported
        let utType: UTType = useJXL ? Self.jpegXLType : .png
        let ext = useJXL ? "jxl" : "png"
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)_\(timestampToken()).\(ext)")
        var props: [CFString: Any] = useJXL
            ? [kCGImageDestinationLossyCompressionQuality: quality]
            : [:]
        if orientation != .up {
            props[kCGImagePropertyOrientation] = orientation.rawValue
        }
        guard writeImageDestination(url: url, utType: utType, cgImage: cgImage, properties: props) else {
            throw NSError(domain: "DuoPhoton.Export", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Failed to export \(ext) image."
            ])
        }
        let size = fileSize(url)
        let saved = saveToPhotos ? await saveImageFileToPhotos(url) : false
        return ExportResult(
            url: url,
            formatLabel: useJXL ? "JPEG XL" : "PNG",
            byteCount: size,
            savedToPhotos: saved,
            note: nil
        )
    }

    func saveVideoFileToPhotos(_ url: URL) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return false }
        return await withCheckedContinuation { continuation in
            PHPhotoLibrary.shared().performChanges({
                let req = PHAssetCreationRequest.forAsset()
                req.addResource(with: .video, fileURL: url, options: nil)
            }) { success, _ in
                continuation.resume(returning: success)
            }
        }
    }

    func saveImageFileToPhotos(_ url: URL) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return false }
        return await withCheckedContinuation { continuation in
            PHPhotoLibrary.shared().performChanges({
                let req = PHAssetCreationRequest.forAsset()
                req.addResource(with: .photo, fileURL: url, options: nil)
            }) { success, _ in
                continuation.resume(returning: success)
            }
        }
    }

    private func writeImageDestination(url: URL, utType: UTType, cgImage: CGImage, properties: [CFString: Any]) -> Bool {
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, utType.identifier as CFString, 1, nil) else {
            return false
        }
        CGImageDestinationAddImage(dest, cgImage, properties as CFDictionary)
        return CGImageDestinationFinalize(dest)
    }

    private func fileSize(_ url: URL) -> Int {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
    }

    private func timestampToken() -> String {
        "\(Int(Date().timeIntervalSince1970 * 1000))_\(UUID().uuidString.prefix(8))"
    }
}

/// Real-time Apple MV-HEVC Spatial Video recorder backed by iOS 27 `TaggedPixelBufferGroupReceiver`.
final class SpatialMVHEVCRecorder: @unchecked Sendable {
    private let writer: AVAssetWriter
    private let receiver: AVAssetWriterInput.TaggedPixelBufferGroupReceiver
    private let lock = NSLock()
    private var started = false
    private var finished = false
    private var appendedFrames = 0
    private let outputURL: URL
    private let baselineMM: Float

    init(
        width: Int,
        height: Int,
        baselineMM: Float,
        horizontalFOVDegrees: Float,
        disparityAdjustment: Float
    ) throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("DuoPhoton_SpatialVideo_\(Int(Date().timeIntervalSince1970))_\(UUID().uuidString.prefix(8)).mov")
        self.outputURL = url
        self.baselineMM = baselineMM

        writer = try AVAssetWriter(outputURL: url, fileType: .mov)

        let compressionProps: [String: Any] = [
            kVTCompressionPropertyKey_MVHEVCVideoLayerIDs as String: [0, 1],
            kVTCompressionPropertyKey_MVHEVCViewIDs as String: [0, 1],
            kVTCompressionPropertyKey_MVHEVCLeftAndRightViewIDs as String: [0, 1],
            kVTCompressionPropertyKey_HasLeftStereoEyeView as String: true,
            kVTCompressionPropertyKey_HasRightStereoEyeView as String: true,
            kVTCompressionPropertyKey_HeroEye as String: kVTHeroEye_Left as String,
            kVTCompressionPropertyKey_StereoCameraBaseline as String: UInt32(max(1000, baselineMM * 1000.0)),
            kVTCompressionPropertyKey_HorizontalFieldOfView as String: UInt32(max(1000, horizontalFOVDegrees * 1000.0)),
            kVTCompressionPropertyKey_HorizontalDisparityAdjustment as String: Int32(max(-10000, min(10000, disparityAdjustment * 10000.0))),
            AVVideoAverageBitRateKey: width * height * 16
        ]

        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: compressionProps
        ]

        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        guard writer.canAdd(input) else {
            throw NSError(domain: "DuoPhoton.MVHEVC", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "AVAssetWriter rejected MV-HEVC spatial input."
            ])
        }
        receiver = writer.inputTaggedPixelBufferGroupReceiver(for: input, pixelBufferAttributes: nil)
        try writer.start()
    }

    func append(left: CVPixelBuffer, right: CVPixelBuffer, pts: CMTime) {
        lock.lock()
        defer { lock.unlock() }
        guard !finished, writer.status == .writing else { return }
        if !started {
            writer.startSession(atSourceTime: pts)
            started = true
        }

        // Pixel buffers are GPU-completed and read-only by the time append is called
        nonisolated(unsafe) let leftBuf = left
        nonisolated(unsafe) let rightBuf = right
        let taggedBuffers: [CMTaggedDynamicBuffer] = [
            CMTaggedDynamicBuffer(
                tags: [.videoLayerID(0), .stereoView(.leftEye)],
                content: CVReadOnlyPixelBuffer(unsafeBuffer: leftBuf)
            ),
            CMTaggedDynamicBuffer(
                tags: [.videoLayerID(1), .stereoView(.rightEye)],
                content: CVReadOnlyPixelBuffer(unsafeBuffer: rightBuf)
            )
        ]
        if (try? receiver.appendImmediately(taggedBuffers, with: pts)) == true {
            appendedFrames += 1
        }
    }

    func finish(saveToPhotos: Bool = true) async throws -> ExportResult {
        let (didStart, frameCnt): (Bool, Int) = lock.withLock {
            finished = true
            return (started, appendedFrames)
        }
        guard didStart, frameCnt > 0 else {
            writer.cancelWriting()
            throw NSError(domain: "DuoPhoton.MVHEVC", code: 12, userInfo: [
                NSLocalizedDescriptionKey: "Record for at least half a second before stopping."
            ])
        }
        receiver.finish()
        await writer.finishWriting()
        if let err = writer.error {
            throw err
        }
        let size = (try? FileManager.default.attributesOfItem(atPath: outputURL.path)[.size] as? Int) ?? 0
        let saved = saveToPhotos ? await MediaExportEngine.shared.saveVideoFileToPhotos(outputURL) : false
        return ExportResult(
            url: outputURL,
            formatLabel: String(format: "MV-HEVC Spatial (%df, %.0fmm)", frameCnt, baselineMM),
            byteCount: size,
            savedToPhotos: saved,
            note: nil
        )
    }
}
