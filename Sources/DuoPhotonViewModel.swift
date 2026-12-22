import AVFoundation
import CoreGraphics
import Foundation
import SwiftUI
import simd

enum PhotonCameraMode: String, CaseIterable, Identifiable, Sendable {
    case lightField = "Light-Field"
    case spatial3D = "Spatial 3D"
    case rawPlus = "RAW+ JXL"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .lightField: return "camera.aperture"
        case .spatial3D: return "view.3d"
        case .rawPlus: return "sparkles.rectangle.stack"
        }
    }
}

enum CoverStudioPreset: String, CaseIterable, Identifiable, Sendable {
    case studioRing = "8x Ring"
    case goldenHour = "Golden 3400K"
    case octaboxPro = "Octabox"
    case twinStrips = "Twin Strips"
    case cinemaSplit = "Cinema Split"
    case cleanMirror = "Clean Mirror"

    var id: String { rawValue }
}

enum DarkroomTab: String, CaseIterable, Identifiable, Sendable {
    case optics = "Optics"
    case studioLight = "Studio Light"
    case film = "Film"
    case export = "Export"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .optics: return "camera.aperture"
        case .studioLight: return "sun.max.fill"
        case .film: return "film"
        case .export: return "square.and.arrow.up"
        }
    }
}

@MainActor
@Observable
final class DuoPhotonViewModel {
    // Core flagship engines
    let spatialEngine = SpatialMultiCamEngine()
    let darkroomEngine = LightFieldDarkroomEngine()
    let bayerEngine = BayerMFSREngine()
    var oled = OuterOLEDController()

    // Camera navigation & live status
    var mode: PhotonCameraMode = .lightField
    var statusText: String = "Starting 82mm Light-Field..."
    var toastMessage: String?
    var isBusy: Bool = false
    var cameraAuthorized: Bool = false
    var activePreviewDevice: AVCaptureDevice?
    var lastExport: ExportResult?
    var lastThumbnail: CGImage?
    var showingCoverPopover: Bool = false

    // Live 100 Hz IMU tremor & photometric telemetry
    var tremor = TremorSnapshot(omegaRadPerSec: 0, predictedBlurPixels: 0, isTripodStill: false, isZeroVelocitySweetSpot: true, history: [])
    var photoMeter: PhotometricMeter?

    // MARK: - 82mm Light-Field & Spatial 3D State
    var stereoCal = StereoCalibrationSettings()
    var liveStereoSize: CGSize = .zero
    var isRecordingSpatialVideo: Bool = false
    var spatialRig: SpatialRigMode = .humanIPDStereo
    var liveFocusDistanceMeters: Float?
    var liveFocusReticle: SIMD2<Float>?
    var activeCoverFillStrobe: Bool = false

    // Cover Screen Studio Preset
    var coverPreset: CoverStudioPreset = .studioRing
    private var didAutoEnableCover: Bool = false

    // MARK: - Interactive Light-Field Darkroom State
    var isDarkroomOpen: Bool = false
    var darkroomTab: DarkroomTab = .optics
    var darkroomSettings = LightFieldDarkroomSettings()
    var darkroomSummary: LightFieldBundleSummary?
    var darkroomImage: CGImage?
    var darkroomFocusMeters: Float?
    var darkroomFocusReticle: SIMD2<Float>?
    var darkroom3DTiltActive: Bool = false
    var darkroomCompareActive: Bool = false
    var darkroomCompareX: CGFloat = 0.5
    var darkroomManualTilt: SIMD2<Float> = .zero

    private let darkroomRenderQueue = DispatchQueue(label: "swift.ide.DuoPhoton.darkroomRender", qos: .userInteractive)
    private var darkroomRenderTicket: Int = 0
    private var parallaxLoopTask: Task<Void, Never>?
    private var parallaxBaseGravity: SIMD3<Float>?
    private var parallaxSmoothedTilt: SIMD2<Float> = .zero

    // MARK: - 14-Bit RAW+ JXL State (from #1)
    var bayerLens: BayerLensChoice = .backWide
    var bayerSettings = OpticalLookSettings()
    var bayerFilmStock: OpticalFilmStock = .neutral
    var bayerTelemetry: BayerCaptureTelemetry?
    var rawDarkroomOpen: Bool = false
    var rawCompareActive: Bool = false
    var rawCompareX: CGFloat = 0.5
    var rawBeforeImage: CGImage?
    var rawFormatInfo: String = ""

    private var switchTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?
    private var bayerRedevelopTask: Task<Void, Never>?
    private var multiCamRunning: Bool = false
    private var bayerRunning: Bool = false

    var activePreviewSession: AVCaptureSession {
        bayerEngine.session
    }

    init() {
        wireCallbacks()
    }

    private func wireCallbacks() {
        SensorPhysicsHub.shared.onTremorUpdate = { [weak self] snap in
            Task { @MainActor [weak self] in
                self?.tremor = snap
            }
        }

        spatialEngine.liveMetalSurface.onFrameSizeChange = { [weak self] w, h in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.liveStereoSize = CGSize(width: w, height: h)
            }
        }

        spatialEngine.onMirrorFrame = { [weak self] mirrorCG in
            Task { @MainActor [weak self] in
                guard let self, self.oled.wantsLiveMirrorFrames else { return }
                self.oled.liveMirrorImage = mirrorCG
            }
        }

        spatialEngine.onRoomKelvin = { [weak self] kelvin in
            Task { @MainActor [weak self] in
                self?.oled.detectedRoomKelvin = kelvin
            }
        }

        spatialEngine.onAutoCalibration = { [weak self] ox, oy, centerDisp in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.stereoCal.rightOffsetX = ox
                self.stereoCal.rightOffsetY = oy
                if let centerDisp {
                    self.stereoCal.bokehFocusDisparityPx = centerDisp
                    if let sample = self.spatialEngine.sampleDisparityAndMetersAt(uv: SIMD2(0.5, 0.5)) {
                        self.liveFocusDistanceMeters = sample.distanceMeters
                    }
                }
            }
        }

        spatialEngine.onStatus = { [weak self] msg in
            Task { @MainActor [weak self] in
                guard let self, !self.isBusy, self.mode != .rawPlus else { return }
                self.statusText = msg
            }
        }

        bayerEngine.onTelemetryUpdate = { [weak self] msg in
            Task { @MainActor [weak self] in
                self?.statusText = msg
            }
        }

        bayerEngine.onPhotometricMeter = { [weak self] meter in
            Task { @MainActor [weak self] in
                self?.photoMeter = meter
            }
        }

        bayerEngine.onMirrorFrame = { [weak self] cg, kelvin in
            Task { @MainActor [weak self] in
                guard let self, self.oled.wantsLiveMirrorFrames else { return }
                self.oled.liveMirrorImage = cg
                self.oled.detectedRoomKelvin = kelvin
            }
        }
    }

    // MARK: - Boot & Lifecycle

    func boot() {
        SensorPhysicsHub.shared.start()
        Task {
            let status = AVCaptureDevice.authorizationStatus(for: .video)
            if status == .authorized {
                cameraAuthorized = true
                activateMode(mode)
            } else if status == .notDetermined {
                let granted = await AVCaptureDevice.requestAccess(for: .video)
                cameraAuthorized = granted
                if granted {
                    activateMode(mode)
                } else {
                    statusText = "Camera permission required in Settings."
                }
            } else {
                statusText = "Camera access denied in Settings."
            }
        }
    }

    func syncHingeAngle(_ deg: Double) {
        spatialEngine.updateHingeAngle(degrees: deg)
    }

    func handleCoverAvailabilityChanged(_ available: Bool) {
        oled.isAvailable = available
        if available && !didAutoEnableCover {
            didAutoEnableCover = true
            oled.isEnabled = true
            applyCoverPreset(.studioRing)
        }
        syncCoverMirrorDemand()
    }

    func syncCoverMirrorDemand() {
        let wants = oled.wantsLiveMirrorFrames
        bayerEngine.setMirrorEnabled(wants && mode == .rawPlus)
        spatialEngine.setWantsMirror(wants && mode != .rawPlus)
        if !wants {
            oled.liveMirrorImage = nil
        }
    }

    func showToast(_ msg: String, durationSeconds: Double = 2.6) {
        toastTask?.cancel()
        toastMessage = msg
        toastTask = Task {
            try? await Task.sleep(for: .milliseconds(Int(durationSeconds * 1000)))
            guard !Task.isCancelled else { return }
            toastMessage = nil
        }
    }

    // MARK: - Mode Switching (Zero-Latency Between Light-Field & Spatial 3D!)

    func activateMode(_ newMode: PhotonCameraMode) {
        mode = newMode
        isDarkroomOpen = false
        rawDarkroomOpen = false
        stop3DTiltLoop()

        if newMode == .lightField {
            stereoCal.previewMode = .stereoBokeh
            stereoCal.bokehWipeX = 0.0
            spatialRig = .humanIPDStereo
            spatialEngine.updateCalibration(stereoCal)
            if multiCamRunning {
                statusText = "82mm Light-Field • Tap to focus"
                syncCoverMirrorDemand()
                return
            }
        } else if newMode == .spatial3D {
            if stereoCal.previewMode == .stereoBokeh {
                stereoCal.previewMode = .anaglyph
            }
            spatialRig = .humanIPDStereo
            spatialEngine.updateCalibration(stereoCal)
            if multiCamRunning {
                statusText = "82mm Human-IPD Spatial 3D"
                syncCoverMirrorDemand()
                return
            }
        }

        switchTask?.cancel()
        switchTask = Task {
            isBusy = true
            defer { isBusy = false }

            if newMode == .rawPlus {
                if multiCamRunning {
                    await spatialEngine.stop()
                    multiCamRunning = false
                }
                do {
                    statusText = "Starting 14-bit Bayer \(bayerLens.rawValue)..."
                    let info = try await bayerEngine.start(lens: bayerLens)
                    bayerRunning = true
                    activePreviewDevice = bayerEngine.activeDevice
                    rawFormatInfo = "\(info.rawFormatFourCC) • \(bayerLens.rawValue)"
                    statusText = "14-bit RAW Ready (\(info.rawFormatFourCC))"
                    syncCoverMirrorDemand()
                } catch {
                    statusText = "RAW Error: \(error.localizedDescription)"
                }
            } else {
                if bayerRunning {
                    await bayerEngine.stop()
                    bayerRunning = false
                }
                do {
                    statusText = "Starting 82mm Dual-Wing MultiCam..."
                    let info = try await spatialEngine.start(rig: spatialRig, calibration: stereoCal)
                    multiCamRunning = true
                    activePreviewDevice = nil
                    statusText = String(format: "82mm Ready • %@ • hw %.2f", info.resolution, info.hardwareCost)
                    syncCoverMirrorDemand()
                } catch {
                    statusText = "MultiCam Error: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Live Light-Field Controls

    func setLiveFStop(_ fStop: Float) {
        stereoCal.liveFStop = fStop
        spatialEngine.updateCalibration(stereoCal)
    }

    func setLiveLensProfile(_ profile: OpticalLensProfile) {
        stereoCal.liveLensProfile = profile
        spatialEngine.updateCalibration(stereoCal)
    }

    func setLiveFilmStock(_ stock: OpticalFilmStock) {
        stereoCal.liveFilmStock = stock
        spatialEngine.updateCalibration(stereoCal)
    }

    func toggleLiveDepthPeek() {
        if stereoCal.previewMode == .depthHeatmap {
            stereoCal.previewMode = .stereoBokeh
        } else {
            stereoCal.previewMode = .depthHeatmap
        }
        spatialEngine.updateCalibration(stereoCal)
    }

    func tapLiveFocus(uv: SIMD2<Float>) {
        stereoCal.bokehFocusUV = uv
        liveFocusReticle = uv
        spatialEngine.focusHardwareAt(uv: uv)
        if let sample = spatialEngine.sampleDisparityAndMetersAt(uv: uv) {
            stereoCal.bokehFocusDisparityPx = sample.disparityPx
            liveFocusDistanceMeters = sample.distanceMeters
            statusText = String(format: "Focus %.2f m • %@ • 82mm", sample.distanceMeters, formatFStop(stereoCal.liveFStop))
        }
        spatialEngine.updateCalibration(stereoCal)
    }

    func recalibrateStereo() {
        if let aligned = spatialEngine.autoAlignStereoEpipolar() {
            stereoCal.rightOffsetX = aligned.offsetX
            stereoCal.rightOffsetY = aligned.offsetY
            spatialEngine.updateCalibration(stereoCal)
            showToast("82mm Epipolar Calibrated")
        } else {
            showToast("Hold steady for calibration...")
        }
    }

    func updateSpatialCalibration() {
        spatialEngine.updateCalibration(stereoCal)
    }

    func setSpatialRig(_ rig: SpatialRigMode) {
        guard rig != spatialRig else { return }
        spatialRig = rig
        switchTask?.cancel()
        switchTask = Task {
            isBusy = true
            defer { isBusy = false }
            await spatialEngine.stop()
            multiCamRunning = false
            do {
                let info = try await spatialEngine.start(rig: rig, calibration: stereoCal)
                multiCamRunning = true
                statusText = String(format: "%@ • hw %.2f", rig.rawValue, info.hardwareCost)
                syncCoverMirrorDemand()
            } catch {
                statusText = "Spatial Rig Error: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Cover Screen Studio (Works Across All Modes!)

    func applyCoverPreset(_ preset: CoverStudioPreset) {
        coverPreset = preset
        oled.lightStageOverrideActive = false
        oled.coverMode = .studioMirror
        if oled.isAvailable { oled.isEnabled = true }

        switch preset {
        case .studioRing:
            oled.catchlightFrame = .ring
            oled.kelvinMode = .matchRoom
            oled.edrBoost = 6.0
        case .goldenHour:
            oled.catchlightFrame = .ring
            oled.kelvinMode = .manual
            oled.kelvin = 3400
            oled.edrBoost = 6.5
        case .octaboxPro:
            oled.catchlightFrame = .octabox
            oled.kelvinMode = .matchRoom
            oled.edrBoost = 6.5
        case .twinStrips:
            oled.catchlightFrame = .twinStrips
            oled.kelvinMode = .matchRoom
            oled.edrBoost = 6.0
        case .cinemaSplit:
            oled.catchlightFrame = .octabox
            oled.kelvinMode = .cinemaSplit
            oled.edrBoost = 6.5
        case .cleanMirror:
            oled.catchlightFrame = .cleanViewfinder
            oled.edrBoost = 1.0
        }
        syncCoverMirrorDemand()
    }

    func toggleCoverEnabled() {
        oled.isEnabled.toggle()
        syncCoverMirrorDemand()
    }

    // MARK: - Primary Capture Actions

    func captureLightFieldPhoto() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                statusText = activeCoverFillStrobe
                    ? "Capturing 10MP 82mm + 2-Zone 8x Cover Strobe..."
                    : "Capturing Simultaneous 10MP Deep Fusion 82mm..."
                let inputs = try await spatialEngine.captureLightFieldInputTextures(
                    activeCoverStrobe: activeCoverFillStrobe,
                    oled: oled
                )

                statusText = "A20 Pro Neural Engine: 82mm Stereo Flow + Hair Matte..."
                let summary = try await darkroomEngine.solveAndLoadBundle(
                    leftTex: inputs.leftTex,
                    rightTex: inputs.rightTex,
                    coverLeftTex: inputs.coverLeftTex,
                    coverRightTex: inputs.coverRightTex,
                    epiDir: inputs.epiDir,
                    baselineMM: inputs.baselineMM,
                    horizontalFOVDegrees: 68.0,
                    captureLabel: inputs.captureLabel
                )

                // Seed Darkroom with live viewfinder's chosen optical settings & crisp subject focus!
                var ds = LightFieldDarkroomSettings()
                ds.fStop = stereoCal.liveFStop
                ds.lensProfile = stereoCal.liveLensProfile
                ds.filmStock = stereoCal.liveFilmStock
                ds.focusDisparityPx = summary.centerDisparityPx
                ds.focusUV = SIMD2(0.5, 0.5)
                ds.focusOnForeground = summary.hasNeuralMatte
                if summary.hasActiveStudioLight {
                    ds.applyStudioPreset(.studioFill)
                }
                ds.studioFalloff = 0.14

                darkroomSummary = summary
                darkroomSettings = ds
                darkroomFocusMeters = summary.centerDistanceMeters
                darkroomFocusReticle = SIMD2(0.5, 0.5)
                darkroom3DTiltActive = false
                darkroomCompareActive = false
                // If user shot with Active Fill ON, jump straight to Studio Light tab so they immediately experience relighting!
                darkroomTab = summary.hasActiveStudioLight ? .studioLight : .optics

                if let cg = darkroomEngine.renderDarkroomPreview(settings: ds) {
                    darkroomImage = cg
                    lastThumbnail = cg
                }
                isDarkroomOpen = true
                statusText = String(format: "%dx%d • %@ (%.0fms)", summary.width, summary.height, summary.depthMethodLabel, summary.solveMS)
            } catch {
                statusText = "Capture Error: \(error.localizedDescription)"
                showToast(error.localizedDescription)
            }
        }
    }

    func captureSpatialPhotoDirect() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                if spatialRig == .dualSensorHDR {
                    statusText = "Saving Dual-Sensor HDR JXL..."
                    let res = try await spatialEngine.captureCurrentPreviewStill(prefix: "DuoPhoton_DualHDR")
                    lastExport = res
                    if let thumb = spatialEngine.grabCurrentPreviewThumbnail() { lastThumbnail = thumb }
                    statusText = "Saved \(res.formatLabel) (\(res.sizeString))"
                    showToast("Saved Dual-HDR JXL to Photos")
                } else {
                    statusText = "Capturing 10MP 82mm Spatial Photo HEIC..."
                    let res = try await spatialEngine.captureSpatialPhoto()
                    lastExport = res
                    if let thumb = spatialEngine.grabCurrentPreviewThumbnail() { lastThumbnail = thumb }
                    statusText = "Saved \(res.formatLabel) (\(res.sizeString))"
                    showToast("Saved 82mm Spatial Photo to Photos")
                }
            } catch {
                statusText = "Spatial Capture Error: \(error.localizedDescription)"
                showToast(error.localizedDescription)
            }
        }
    }

    func toggleSpatialVideoRecording() {
        if isRecordingSpatialVideo {
            Task {
                isBusy = true
                defer { isBusy = false }
                do {
                    let res = try await spatialEngine.stopSpatialVideoRecording()
                    isRecordingSpatialVideo = false
                    oled.isRecordingIndicator = false
                    lastExport = res
                    statusText = "Saved \(res.formatLabel) (\(res.sizeString))"
                    showToast("Saved 3D Spatial Video to Photos")
                } catch {
                    isRecordingSpatialVideo = false
                    oled.isRecordingIndicator = false
                    statusText = "3D Video Error: \(error.localizedDescription)"
                }
            }
        } else {
            do {
                try spatialEngine.startSpatialVideoRecording()
                isRecordingSpatialVideo = true
                oled.isRecordingIndicator = true
                statusText = "Recording 82mm 3D MV-HEVC..."
            } catch {
                statusText = "3D Video Error: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Interactive Light-Field Darkroom Actions

    func reopenDarkroom() {
        if mode == .rawPlus {
            if bayerTelemetry != nil {
                rawDarkroomOpen = true
            }
        } else if darkroomEngine.hasBundle {
            isDarkroomOpen = true
        }
    }

    func closeDarkroom() {
        stop3DTiltLoop()
        isDarkroomOpen = false
    }

    func scheduleDarkroomRender() {
        guard !darkroom3DTiltActive else { return }
        darkroomRenderTicket += 1
        let ticket = darkroomRenderTicket
        let cfg = darkroomSettings
        let engine = darkroomEngine
        darkroomRenderQueue.async { [weak self] in
            guard let cg = engine.renderDarkroomPreview(settings: cfg) else { return }
            Task { @MainActor [weak self] in
                guard let self, self.darkroomRenderTicket == ticket else { return }
                self.darkroomImage = cg
                self.lastThumbnail = cg
            }
        }
    }

    func tapDarkroomRefocus(uv: SIMD2<Float>) {
        darkroomFocusReticle = uv
        if let sample = darkroomEngine.sampleFocusAt(uv: uv) {
            darkroomSettings.focusUV = uv
            darkroomSettings.focusDisparityPx = sample.disparityPx
            darkroomSettings.focusOnForeground = sample.isForeground
            darkroomFocusMeters = sample.distanceMeters
            scheduleDarkroomRender()
        }
    }

    func applyStudioLightPreset(_ preset: StudioLightPreset) {
        stop3DTiltLoop()
        darkroomCompareActive = false
        darkroomSettings.wipeX = 0.0
        darkroomSettings.showDepthMap = false
        darkroomSettings.applyStudioPreset(preset)
        scheduleDarkroomRender()
    }

    func toggleDarkroomCompare() {
        darkroomCompareActive.toggle()
        if darkroomCompareActive {
            stop3DTiltLoop()
            darkroomSettings.showDepthMap = false
            darkroomSettings.showLightMapProof = false
            darkroomSettings.wipeX = Float(darkroomCompareX)
        } else {
            darkroomSettings.wipeX = 0.0
        }
        scheduleDarkroomRender()
    }

    func updateDarkroomCompareX(_ x: CGFloat) {
        darkroomCompareX = max(0.06, min(0.94, x))
        if darkroomCompareActive {
            darkroomSettings.wipeX = Float(darkroomCompareX)
            scheduleDarkroomRender()
        }
    }

    func toggleDarkroomDepthView() {
        stop3DTiltLoop()
        darkroomCompareActive = false
        darkroomSettings.wipeX = 0.0
        darkroomSettings.showLightMapProof = false
        darkroomSettings.showDepthMap.toggle()
        scheduleDarkroomRender()
    }

    func toggleDarkroom3DTilt() {
        if darkroom3DTiltActive {
            stop3DTiltLoop()
            scheduleDarkroomRender()
        } else {
            darkroomCompareActive = false
            darkroomSettings.wipeX = 0.0
            darkroomSettings.showDepthMap = false
            darkroomSettings.showLightMapProof = false
            start3DTiltLoop()
        }
    }

    func setManual3DTilt(_ tilt: SIMD2<Float>) {
        darkroomManualTilt = SIMD2(max(-1, min(1, tilt.x)), max(-1, min(1, tilt.y)))
        if !darkroom3DTiltActive {
            start3DTiltLoop()
        }
    }

    private func start3DTiltLoop() {
        stop3DTiltLoop()
        darkroom3DTiltActive = true
        parallaxBaseGravity = SensorPhysicsHub.shared.latestSample()?.gravity
        parallaxSmoothedTilt = .zero
        darkroomManualTilt = .zero

        parallaxLoopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.darkroom3DTiltActive, self.isDarkroomOpen else { break }
                var target = self.darkroomManualTilt
                if simd_length(target) < 0.01, let sample = SensorPhysicsHub.shared.latestSample() {
                    if self.parallaxBaseGravity == nil { self.parallaxBaseGravity = sample.gravity }
                    if let base = self.parallaxBaseGravity {
                        let dg = sample.gravity - base
                        // Responsive gentle wrist tilt (+/- 18 degrees spans full stereo parallax!)
                        target = SIMD2(
                            max(-1.0, min(1.0, dg.x * 3.4)),
                            max(-1.0, min(1.0, dg.y * 2.6))
                        )
                    }
                }
                self.parallaxSmoothedTilt = self.parallaxSmoothedTilt * 0.72 + target * 0.28
                let t = self.parallaxSmoothedTilt
                let cfg = self.darkroomSettings
                let engine = self.darkroomEngine
                if let cg = await withCheckedContinuation({ (cont: CheckedContinuation<CGImage?, Never>) in
                    self.darkroomRenderQueue.async {
                        cont.resume(returning: engine.render3DParallax(tiltX: t.x, tiltY: t.y, settings: cfg))
                    }
                }) {
                    if self.darkroom3DTiltActive {
                        self.darkroomImage = cg
                    }
                }
                try? await Task.sleep(for: .milliseconds(24))
            }
        }
    }

    private func stop3DTiltLoop() {
        darkroom3DTiltActive = false
        parallaxLoopTask?.cancel()
        parallaxLoopTask = nil
        parallaxBaseGravity = nil
    }

    func exportDarkroomHDRJXL() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                let res = try await darkroomEngine.exportHDRJXL(settings: darkroomSettings)
                lastExport = res
                showToast("Saved HDR JXL (\(res.sizeString)) to Photos")
            } catch {
                showToast("JXL Error: \(error.localizedDescription)")
            }
        }
    }

    func exportDarkroomSpatialPhoto() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                let res = try await darkroomEngine.exportSpatialPhoto(disparityAdjustment: stereoCal.disparityAdjustment)
                lastExport = res
                showToast("Saved 82mm Spatial HEIC (\(res.sizeString))")
            } catch {
                showToast("Spatial HEIC Error: \(error.localizedDescription)")
            }
        }
    }

    func exportDarkroomDepthMap() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                let res = try await darkroomEngine.exportDepthMapJXL(settings: darkroomSettings)
                lastExport = res
                showToast("Saved Depth Map (\(res.sizeString))")
            } catch {
                showToast("Depth Export Error: \(error.localizedDescription)")
            }
        }
    }

    // MARK: - 14-Bit Optical RAW+ JXL Actions (from #1)

    func selectBayerLens(_ lens: BayerLensChoice) {
        bayerLens = lens
        if mode == .rawPlus {
            activateMode(.rawPlus)
        }
    }

    func applyBayerFilmStock(_ stock: OpticalFilmStock) {
        bayerFilmStock = stock
        bayerSettings.filmStock = stock
        switch stock {
        case .neutral:
            bayerSettings.highlightShoulder = 0.40
            bayerSettings.shadowToe = 0.25
            bayerSettings.halationAmount = 0.0
            bayerSettings.grainAmount = 0.06
            bayerSettings.opticalDeconv = 0.45
        case .portra400:
            bayerSettings.highlightShoulder = 0.65
            bayerSettings.shadowToe = 0.12
            bayerSettings.halationAmount = 0.12
            bayerSettings.grainAmount = 0.18
            bayerSettings.opticalDeconv = 0.30
        case .cinestill800T:
            bayerSettings.highlightShoulder = 0.55
            bayerSettings.shadowToe = 0.32
            bayerSettings.halationAmount = 0.72
            bayerSettings.grainAmount = 0.24
            bayerSettings.opticalDeconv = 0.35
        case .leicaMono:
            bayerSettings.highlightShoulder = 0.48
            bayerSettings.shadowToe = 0.48
            bayerSettings.halationAmount = 0.08
            bayerSettings.grainAmount = 0.42
            bayerSettings.opticalDeconv = 0.55
        case .velvia50:
            bayerSettings.highlightShoulder = 0.35
            bayerSettings.shadowToe = 0.42
            bayerSettings.halationAmount = 0.05
            bayerSettings.grainAmount = 0.08
            bayerSettings.opticalDeconv = 0.60
        }
        if rawDarkroomOpen && bayerEngine.hasCachedLinearCapture {
            scheduleBayerRedevelop()
        }
    }

    func scheduleBayerRedevelop() {
        guard rawDarkroomOpen && bayerEngine.hasCachedLinearCapture else { return }
        bayerRedevelopTask?.cancel()
        bayerRedevelopTask = Task {
            try? await Task.sleep(for: .milliseconds(140))
            guard !Task.isCancelled else { return }
            redevelopBayer(saveToPhotos: false)
        }
    }

    func captureBayerRAWPlus() {
        guard !isBusy else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                if oled.isAvailable && oled.isEnabled && oled.shutterSyncFlash {
                    Task { await oled.triggerShutterFlashBurst(holdMS: 220) }
                }
                let tel = try await bayerEngine.captureBayerMFSR(settings: bayerSettings)
                bayerTelemetry = tel
                rawBeforeImage = bayerEngine.lastNormalRefCG
                lastExport = tel.exportResult
                lastThumbnail = tel.previewImage
                rawDarkroomOpen = true
                statusText = String(format: "%d× 14-bit RAW → %@ (%@)", tel.frameCount, tel.exportResult.formatLabel, tel.exportResult.sizeString)
                showToast("Saved \(tel.exportResult.formatLabel) (\(tel.exportResult.sizeString))")
            } catch {
                statusText = "RAW Capture Error: \(error.localizedDescription)"
                showToast(error.localizedDescription)
            }
        }
    }

    func redevelopBayer(saveToPhotos: Bool) {
        guard !isBusy, bayerEngine.hasCachedLinearCapture else { return }
        Task {
            isBusy = true
            defer { isBusy = false }
            do {
                let tel = try await bayerEngine.redevelopLastCapture(settings: bayerSettings, saveToPhotos: saveToPhotos)
                bayerTelemetry = tel
                lastExport = tel.exportResult
                lastThumbnail = tel.previewImage
                if saveToPhotos {
                    showToast("Saved \(tel.exportResult.formatLabel) (\(tel.exportResult.sizeString))")
                }
            } catch {
                showToast(error.localizedDescription)
            }
        }
    }

    // MARK: - Formatting Helpers

    func formatFStop(_ f: Float) -> String {
        f < 2.0 ? String(format: "f/%.2f", f) : String(format: "f/%.1f", f)
    }
}
