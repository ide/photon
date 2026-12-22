import AVFoundation
import CoreGraphics
import Metal
import QuartzCore
import SwiftUI
import UIKit
import simd

enum CoverRotationOverride: Int, CaseIterable, Identifiable, Sendable {
    case auto = -1
    case deg0 = 0
    case deg90 = 90
    case deg180 = 180
    case deg270 = 270

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .deg0: return "0°"
        case .deg90: return "90°"
        case .deg180: return "180°"
        case .deg270: return "270°"
        }
    }
}

enum CoverScreenMode: String, CaseIterable, Identifiable, Sendable {
    case studioMirror = "Subject Mirror + Catchlight"
    case lightStage = "Full-Screen Light Emitter"

    var id: String { rawValue }
}

enum CoverCatchlightFrame: Int32, CaseIterable, Identifiable, Sendable {
    case ring = 20
    case octabox = 21
    case twinStrips = 22
    case cleanViewfinder = 24

    var id: Int32 { rawValue }

    var label: String {
        switch self {
        case .ring: return "8x EDR Ring Catchlight"
        case .octabox: return "8x EDR Octabox Frame"
        case .twinStrips: return "8x EDR Twin Strip-Boxes"
        case .cleanViewfinder: return "Clean Mirror (No Border)"
        }
    }
}

enum CoverKelvinMode: String, CaseIterable, Identifiable, Sendable {
    case manual = "Manual Kelvin"
    case matchRoom = "Auto Match Room"
    case cinemaSplit = "Cinema Split-Tone"

    var id: String { rawValue }
}

enum OuterOLEDPattern: Int32, CaseIterable, Identifiable, Sendable {
    case off = 0
    case softbox = 1
    case quadLeft = 3
    case quadRight = 4
    case catchlightRing = 20
    case catchlightOctabox = 21
    case catchlightStrips = 22
    case transparentClear = 24

    var id: Int32 { rawValue }
}

struct HingeState: Sendable, Equatable {
    var available: Bool = false
    var statusLabel: String = "flat/unknown"
    var angleDegrees: Double = 180.0
}

@MainActor
@Observable
final class OuterOLEDController {
    var isAvailable: Bool = false
    var isEnabled: Bool = false
    var coverMode: CoverScreenMode = .studioMirror
    var catchlightFrame: CoverCatchlightFrame = .ring
    var kelvinMode: CoverKelvinMode = .manual
    var coverRotationOverride: CoverRotationOverride = .auto
    var autoCoverRotationDeg: Double = 0.0
    var coverOrientationDebug: String = "—"
    var showGazeGuide: Bool = true
    var shutterSyncFlash: Bool = true
    var isFlashBursting: Bool = false
    var isRecordingIndicator: Bool = false
    var lightStageOverrideActive: Bool = false

    /// Effective clockwise rotation (0/90/180/270°) to keep cover screen text and mirror upright to gravity.
    var effectiveCoverRotationDeg: Double {
        coverRotationOverride == .auto ? autoCoverRotationDeg : Double(coverRotationOverride.rawValue)
    }

    var pattern: OuterOLEDPattern = .softbox
    var edrBoost: Float = 5.5
    var kelvin: Float = 5600.0
    var detectedRoomKelvin: Float = 5200.0
    var currentEDRHeadroom: Double = 1.0
    var potentialEDRHeadroom: Double = 1.0
    var hinge = HingeState()

    var liveMirrorImage: CGImage?

    var wantsLiveMirrorFrames: Bool {
        isAvailable && isEnabled && coverMode == .studioMirror && !lightStageOverrideActive && !isFlashBursting
    }

    var effectivePattern: OuterOLEDPattern {
        if lightStageOverrideActive {
            return pattern
        }
        if isFlashBursting {
            return .softbox
        }
        if coverMode == .studioMirror {
            return OuterOLEDPattern(rawValue: catchlightFrame.rawValue) ?? .catchlightRing
        }
        return pattern
    }

    var effectiveKelvin: Float {
        switch kelvinMode {
        case .manual:
            return kelvin
        case .matchRoom:
            return max(2700, min(8000, detectedRoomKelvin))
        case .cinemaSplit:
            // Complementary warm/cool split-tone fill relative to a 5200K daylight pivot
            let room = max(2700, min(8000, detectedRoomKelvin))
            return max(2700, min(8000, 10400.0 - room))
        }
    }

    var effectiveEDRBoost: Float {
        isFlashBursting ? Float(max(4.0, potentialEDRHeadroom)) : edrBoost
    }

    /// Approximates Planckian blackbody RGB tint from effective color temperature (2700K–8000K).
    var linearTintRGB: SIMD3<Float> {
        let t = max(2000.0, min(10000.0, effectiveKelvin)) / 100.0
        let r: Float
        let g: Float
        let b: Float
        if t <= 66.0 {
            r = 1.0
            g = max(0, min(1, Float(0.390081578769 * log(Double(t)) - 0.631841443788)))
        } else {
            r = max(0, min(1, Float(1.292936186062 * pow(Double(t - 60.0), -0.133205))))
            g = max(0, min(1, Float(1.129890860895 * pow(Double(t - 60.0), -0.075515))))
        }
        if t >= 66.0 {
            b = 1.0
        } else if t <= 19.0 {
            b = 0.0
        } else {
            b = max(0, min(1, Float(0.543207 * log(Double(t - 10.0)) - 1.196254)))
        }
        return SIMD3<Float>(r, g, b)
    }

    func triggerShutterFlashBurst(holdMS: Int = 240) async {
        guard isAvailable && isEnabled && shutterSyncFlash && !lightStageOverrideActive else { return }
        isFlashBursting = true
        try? await Task.sleep(for: .milliseconds(holdMS))
        isFlashBursting = false
    }
}

/// Duo Cover Screen (`CameraCaptureAccessory`) studio view combining a gravity-upright mirrored viewfinder,
/// an 8x EDR Metal catchlight border, and an eye-line cue.
struct OuterCoverScreenStudioView: View {
    let oled: OuterOLEDController

    var body: some View {
        GeometryReader { geo in
            let rotDeg = oled.effectiveCoverRotationDeg
            let normRot = (Int(rotDeg.rounded()) % 360 + 360) % 360
            let isSideways = (normRot == 90 || normRot == 270)
            let contentW = isSideways ? geo.size.height : geo.size.width
            let contentH = isSideways ? geo.size.width : geo.size.height
            let stripAxisFlag: Float = (!oled.lightStageOverrideActive && oled.effectivePattern == .catchlightStrips && isSideways) ? 1.0 : 0.0

            ZStack {
                Color.black

                if oled.coverMode == .studioMirror && !oled.lightStageOverrideActive && !oled.isFlashBursting {
                    ZStack {
                        if let cg = oled.liveMirrorImage {
                            Image(decorative: cg, scale: 1.0)
                                .resizable()
                                .scaledToFill()
                                .frame(width: contentW, height: contentH)
                                .scaleEffect(x: -1, y: 1)
                                .clipped()
                        } else {
                            VStack(spacing: 8) {
                                Image(systemName: "camera.aperture")
                                    .font(.largeTitle)
                                    .foregroundStyle(.cyan.opacity(0.6))
                                Text("DuoPhoton Cover Monitor")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.white.opacity(0.6))
                            }
                        }
                    }
                    .frame(width: contentW, height: contentH)
                    .rotationEffect(.degrees(Double(normRot)))
                    .frame(width: geo.size.width, height: geo.size.height)
                    .clipped()
                }

                OuterEDRMetalView(
                    pattern: oled.effectivePattern,
                    edrBoost: oled.effectiveEDRBoost,
                    tintRGB: oled.linearTintRGB,
                    stripAxisFlag: stripAxisFlag,
                    onEDRUpdate: { curEDR, potEDR in
                        oled.currentEDRHeadroom = curEDR
                        oled.potentialEDRHeadroom = potEDR
                    },
                    onCoverOrientationUpdate: { autoDeg, debugText in
                        if oled.autoCoverRotationDeg != autoDeg {
                            oled.autoCoverRotationDeg = autoDeg
                        }
                        if oled.coverOrientationDebug != debugText {
                            oled.coverOrientationDebug = debugText
                        }
                    }
                )
                .frame(width: geo.size.width, height: geo.size.height)
                .allowsHitTesting(false)

                if oled.coverMode == .studioMirror && !oled.lightStageOverrideActive && !oled.isFlashBursting {
                    VStack {
                        if oled.showGazeGuide {
                            HStack(spacing: 6) {
                                Image(systemName: "arrow.up.circle.fill")
                                    .foregroundStyle(.cyan)
                                Text("LOOK AT CAMERA LENS")
                                    .font(.caption2.monospaced().bold())
                                    .foregroundStyle(.white)
                                if oled.isRecordingIndicator {
                                    Circle().fill(.red).frame(width: 8, height: 8)
                                }
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(.black.opacity(0.72), in: Capsule())
                            .padding(.top, 18)
                        }
                        Spacer()
                    }
                    .frame(width: contentW, height: contentH)
                    .rotationEffect(.degrees(Double(normRot)))
                    .frame(width: geo.size.width, height: geo.size.height)
                    .allowsHitTesting(false)
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .clipped()
        }
        .ignoresSafeArea()
    }
}

private struct EDROLEDUniformsGPU {
    var mode: Int32
    var edrBoost: Float
    var stripAxisFlag: Float
    var pad0: Float
    var tintAndAspect: SIMD4<Float>
}

/// Extended Linear Display P3 (`rgba16Float`) transparent-capable Metal emitter for Duo's outer OLED display.
struct OuterEDRMetalView: UIViewRepresentable {
    let pattern: OuterOLEDPattern
    let edrBoost: Float
    let tintRGB: SIMD3<Float>
    let stripAxisFlag: Float
    let onEDRUpdate: @MainActor (Double, Double) -> Void
    let onCoverOrientationUpdate: @MainActor (Double, String) -> Void

    func makeUIView(context: Context) -> OuterEDRUIView {
        let view = OuterEDRUIView()
        view.onEDRUpdate = onEDRUpdate
        view.onCoverOrientationUpdate = onCoverOrientationUpdate
        return view
    }

    func updateUIView(_ uiView: OuterEDRUIView, context: Context) {
        uiView.pattern = pattern
        uiView.edrBoost = edrBoost
        uiView.tintRGB = tintRGB
        uiView.stripAxisFlag = stripAxisFlag
        uiView.onEDRUpdate = onEDRUpdate
        uiView.onCoverOrientationUpdate = onCoverOrientationUpdate
        uiView.renderFrame()
    }

    final class OuterEDRUIView: UIView {
        override class var layerClass: AnyClass { CAMetalLayer.self }

        var pattern: OuterOLEDPattern = .softbox
        var edrBoost: Float = 5.0
        var tintRGB: SIMD3<Float> = SIMD3(1, 1, 1)
        var stripAxisFlag: Float = 0.0
        var onEDRUpdate: (@MainActor (Double, Double) -> Void)?
        var onCoverOrientationUpdate: (@MainActor (Double, String) -> Void)?

        private let metal = MetalContext.shared
        private var pollTask: Task<Void, Never>?
        private var refCoordinator: AVCaptureDevice.RotationCoordinator?
        private var captureAngleObs: NSKeyValueObservation?
        private var lastReportedAutoDeg: Double = -1
        private var lastReportedDebug: String = ""
        private var lastRenderedBounds: CGSize = .zero

        override init(frame: CGRect) {
            super.init(frame: frame)
            setupLayer()
        }

        required init?(coder: NSCoder) {
            super.init(coder: coder)
            setupLayer()
        }

        private func setupLayer() {
            backgroundColor = .clear
            isOpaque = false
            guard let metalLayer = layer as? CAMetalLayer else { return }
            metalLayer.device = metal.device
            metalLayer.pixelFormat = .rgba16Float
            metalLayer.wantsExtendedDynamicRangeContent = true
            metalLayer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
            metalLayer.isOpaque = false
            metalLayer.framebufferOnly = true
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            pollTask?.cancel()
            pollTask = nil
            captureAngleObs?.invalidate()
            captureAngleObs = nil
            refCoordinator = nil
            renderFrame()
            if window != nil {
                installCoverOrientationObserver()
                pollTask = Task { @MainActor [weak self] in
                    while !Task.isCancelled {
                        guard let self else { break }
                        if let screen = self.window?.screen {
                            self.onEDRUpdate?(Double(screen.currentEDRHeadroom), Double(screen.potentialEDRHeadroom))
                        }
                        self.publishCoverOrientation()
                        if self.bounds.size != self.lastRenderedBounds {
                            self.renderFrame()
                        }
                        try? await Task.sleep(for: .milliseconds(350))
                    }
                }
            }
        }

        private func installCoverOrientationObserver() {
            guard let backWide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
                return
            }
            let coord = AVCaptureDevice.RotationCoordinator(device: backWide, previewLayer: self.layer)
            refCoordinator = coord
            captureAngleObs = coord.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.initial, .new]) { [weak self] _, _ in
                Task { @MainActor in
                    self?.publishCoverOrientation()
                }
            }
        }

        private func publishCoverOrientation() {
            guard let coord = refCoordinator, let win = window else { return }
            let portraitRef = coord.videoRotationAngleRelative(toDeviceOrientation: .portrait)
            let captureAngle = coord.videoRotationAngleForHorizonLevelCapture
            let previewAngle = coord.videoRotationAngleForHorizonLevelPreview
            let nativeCoverUP = (Int((captureAngle - portraitRef).rounded()) % 360 + 360) % 360

            let sceneOrient = win.windowScene?.effectiveGeometry.interfaceOrientation ?? .portrait
            let sceneName: String
            let coverSceneCW: Int
            switch sceneOrient {
            case .landscapeRight:
                coverSceneCW = 90
                sceneName = "LRight"
            case .portraitUpsideDown:
                coverSceneCW = 180
                sceneName = "PUpside"
            case .landscapeLeft:
                coverSceneCW = 270
                sceneName = "LLeft"
            default:
                coverSceneCW = 0
                sceneName = "Port"
            }

            let netDeg = Double((nativeCoverUP - coverSceneCW + 360) % 360)
            let w = Int(win.bounds.width.rounded())
            let h = Int(win.bounds.height.rounded())
            let dbg = "\(w)x\(h) \(sceneName) • cap \(Int(captureAngle))° prev \(Int(previewAngle))° ref \(Int(portraitRef))° -> rot \(Int(netDeg))°"
            if lastReportedAutoDeg != netDeg || lastReportedDebug != dbg {
                lastReportedAutoDeg = netDeg
                lastReportedDebug = dbg
                onCoverOrientationUpdate?(netDeg, dbg)
            }
        }

        isolated deinit {
            pollTask?.cancel()
            captureAngleObs?.invalidate()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            guard let metalLayer = layer as? CAMetalLayer else { return }
            let scale = window?.screen.scale ?? 3.0
            metalLayer.contentsScale = scale
            metalLayer.drawableSize = CGSize(
                width: max(1, bounds.width * scale),
                height: max(1, bounds.height * scale)
            )
            renderFrame()
            Task { @MainActor [weak self] in
                self?.publishCoverOrientation()
            }
        }

        func renderFrame() {
            guard bounds.width > 0, bounds.height > 0,
                  let metalLayer = layer as? CAMetalLayer else { return }

            let scale = window?.screen.scale ?? 3.0
            let targetW = max(1.0, (bounds.width * scale).rounded())
            let targetH = max(1.0, (bounds.height * scale).rounded())
            if metalLayer.contentsScale != scale {
                metalLayer.contentsScale = scale
            }
            if metalLayer.drawableSize.width != targetW || metalLayer.drawableSize.height != targetH {
                metalLayer.drawableSize = CGSize(width: targetW, height: targetH)
            }
            lastRenderedBounds = bounds.size

            guard let drawable = metalLayer.nextDrawable(),
                  let cmd = metal.commandQueue.makeCommandBuffer() else { return }

            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = drawable.texture
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

            if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
                enc.setRenderPipelineState(metal.edrRenderPipeline)
                let pot = Float(window?.screen.potentialEDRHeadroom ?? 8.0)
                let aspect = Float(drawable.texture.height) / Float(max(1, drawable.texture.width))
                var uniforms = EDROLEDUniformsGPU(
                    mode: pattern.rawValue,
                    edrBoost: min(edrBoost, max(1.0, pot)),
                    stripAxisFlag: stripAxisFlag,
                    pad0: 0,
                    tintAndAspect: SIMD4<Float>(tintRGB.x, tintRGB.y, tintRGB.z, aspect)
                )
                enc.setFragmentBytes(&uniforms, length: MemoryLayout<EDROLEDUniformsGPU>.stride, index: 0)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
            cmd.present(drawable)
            cmd.commit()
        }
    }
}

/// Observes `UIHingeInteraction` to report Duo fold state and angle.
struct HingeTrackerView: UIViewRepresentable {
    var onUpdate: @MainActor (HingeState) -> Void

    func makeUIView(context: Context) -> HingeHostView {
        let view = HingeHostView()
        view.backgroundColor = .clear
        view.isUserInteractionEnabled = false
        view.onUpdate = onUpdate
        view.install()
        return view
    }

    func updateUIView(_ uiView: HingeHostView, context: Context) {
        uiView.onUpdate = onUpdate
    }

    final class HingeHostView: UIView {
        var onUpdate: (@MainActor (HingeState) -> Void)?
        private var interaction: UIHingeInteraction?

        func install() {
            let inter = UIHingeInteraction { [weak self] _, update in
                guard let self else { return }
                guard let hinge = update.hinge else {
                    self.onUpdate?(HingeState(available: false, statusLabel: "unavailable", angleDegrees: 180))
                    return
                }
                let label: String
                switch hinge.status {
                case .closed: label = "Closed"
                case .partiallyOpen: label = "Partially Open"
                case .fullyOpen: label = "Flat (Open)"
                default: label = "Unknown"
                }
                let deg = Double(hinge.angle) * 180.0 / .pi
                self.onUpdate?(HingeState(available: true, statusLabel: label, angleDegrees: deg))
            }
            addInteraction(inter)
            interaction = inter
        }
    }
}
