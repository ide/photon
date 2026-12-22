import SwiftUI
import UIKit

private let leicaBrass = Color(red: 0.96, green: 0.78, blue: 0.30)

struct ContentView: View {
    @State private var vm = DuoPhotonViewModel()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Main Live Camera Viewfinder
            liveCameraStage

            // Interactive Full-Screen Light-Field Darkroom
            if vm.isDarkroomOpen {
                LightFieldDarkroomOverlay(vm: vm)
                    .transition(.opacity.combined(with: .scale(scale: 0.98)))
            }

            // Interactive 14-Bit RAW+ JXL Darkroom
            if vm.rawDarkroomOpen {
                RawPlusDarkroomOverlay(vm: vm)
                    .transition(.opacity.combined(with: .scale(scale: 0.98)))
            }

            // Subtle floating toast
            if let toast = vm.toastMessage {
                VStack {
                    Text(toast)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.black)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(leicaBrass, in: Capsule())
                        .shadow(color: .black.opacity(0.45), radius: 10, y: 4)
                        .padding(.top, 64)
                    Spacer()
                }
                .allowsHitTesting(false)
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .animation(.easeOut(duration: 0.2), value: vm.isDarkroomOpen)
        .animation(.easeOut(duration: 0.2), value: vm.rawDarkroomOpen)
        .animation(.easeOut(duration: 0.18), value: vm.toastMessage)
        .ignoresSafeArea(.keyboard)
        .background {
            HingeTrackerView { h in
                vm.oled.hinge = h
                vm.syncHingeAngle(h.angleDegrees)
            }
            .allowsHitTesting(false)
        }
        .sceneAccessory {
            CameraCaptureAccessory(isEnabled: $vm.oled.isEnabled) {
                OuterCoverScreenStudioView(oled: vm.oled)
            }
            .onAvailabilityChange { avail in
                vm.handleCoverAvailabilityChanged(avail)
            }
        }
        .sheet(isPresented: $vm.showingCoverPopover) {
            CoverStudioSheet(vm: vm)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
        }
        .preferredColorScheme(.dark)
        .onAppear {
            vm.boot()
        }
    }

    // MARK: - Full-Bleed Live Camera Stage

    private var liveCameraStage: some View {
        ZStack {
            // Layer 0: Full-bleed live optical feed
            if vm.mode == .rawPlus {
                CameraPreviewView(session: vm.activePreviewSession, device: vm.activePreviewDevice)
                    .ignoresSafeArea()
            } else {
                liveStereoCanvas
            }

            // Layer 1: Minimal Leica HUD (Top + Bottom floating translucent glass bars)
            VStack(spacing: 0) {
                topHUDBar
                    .padding(.horizontal, 14)
                    .padding(.top, 10)

                Spacer()

                bottomControlDock
            }
        }
    }

    private var liveStereoCanvas: some View {
        GeometryReader { geo in
            let texW = max(1, Int(vm.liveStereoSize.width))
            let texH = max(1, Int(vm.liveStereoSize.height))
            let fitted = (vm.liveStereoSize.width > 1)
                ? aspectFitRect(imageWidth: texW, imageHeight: texH, in: geo.size)
                : CGRect(origin: .zero, size: geo.size)

            ZStack {
                Color.black

                // Zero-copy 60fps HDR Metal CAMetalLayer viewfinder (razor-sharp optical glass, ZERO smear!)
                MetalLiveCanvasView(host: vm.spatialEngine.liveMetalSurface)
                    .frame(width: geo.size.width, height: geo.size.height)

                if vm.liveStereoSize.width <= 1 {
                    VStack(spacing: 12) {
                        ProgressView().tint(leicaBrass)
                        Text(vm.statusText)
                            .font(.caption.monospaced())
                            .foregroundStyle(.white.opacity(0.75))
                    }
                } else {
                    // Tap-to-focus 82mm Rangefinder reticle in Light-Field mode
                    if vm.mode == .lightField, let ret = vm.liveFocusReticle {
                        let rx = fitted.minX + CGFloat(ret.x) * fitted.width
                        let ry = fitted.minY + CGFloat(ret.y) * fitted.height
                        FocusReticleView(
                            distanceMeters: vm.liveFocusDistanceMeters,
                            fStopLabel: vm.formatFStop(vm.stereoCal.liveFStop)
                        )
                        .position(x: rx, y: ry)
                        .allowsHitTesting(false)
                    }

                    // Tap to focus & measure 82mm physical distance
                    Color.clear
                        .contentShape(Rectangle())
                        .onTapGesture { location in
                            guard vm.mode == .lightField else { return }
                            let u = Float(max(0.02, min(0.98, (location.x - fitted.minX) / max(1, fitted.width))))
                            let v = Float(max(0.02, min(0.98, (location.y - fitted.minY) / max(1, fitted.height))))
                            vm.tapLiveFocus(uv: SIMD2(u, v))
                        }
                }
            }
        }
        .ignoresSafeArea()
    }

    // MARK: - Top Minimal HUD Bar

    private var topHUDBar: some View {
        HStack(spacing: 8) {
            // Mode Switcher Pill (3 Focused Flagship Modes)
            HStack(spacing: 2) {
                ForEach(PhotonCameraMode.allCases) { m in
                    Button {
                        vm.activateMode(m)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: m.icon)
                                .font(.caption2.weight(.semibold))
                            Text(m.rawValue)
                                .font(.caption2.weight(.semibold))
                        }
                        .foregroundStyle(vm.mode == m ? .black : .white.opacity(0.85))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(vm.mode == m ? leicaBrass : Color.clear, in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(3)
            .background(.black.opacity(0.62), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.14), lineWidth: 0.8))

            Spacer(minLength: 4)

            // Compact live telemetry readout
            telemetryBadge

            // 1-Tap Stereo Calibrate button (in 82mm modes)
            if vm.mode != .rawPlus {
                Button {
                    vm.recalibrateStereo()
                } label: {
                    Image(systemName: "scope")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(width: 32, height: 32)
                        .background(.black.opacity(0.62), in: Circle())
                        .overlay(Circle().stroke(.white.opacity(0.16), lineWidth: 0.8))
                }
                .buttonStyle(.plain)
            }

            // Cover Screen Studio Pill (works across ALL modes!)
            Button {
                vm.showingCoverPopover = true
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: vm.oled.isEnabled ? "sun.max.fill" : "sun.max")
                        .font(.caption2.weight(.bold))
                    Text(vm.oled.isAvailable ? (vm.oled.isEnabled ? "Cover" : "Off") : "Cover")
                        .font(.caption2.weight(.semibold))
                }
                .foregroundStyle(vm.oled.isEnabled && vm.oled.isAvailable ? .black : .white.opacity(0.88))
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(
                    (vm.oled.isEnabled && vm.oled.isAvailable ? leicaBrass : Color.black.opacity(0.62)),
                    in: Capsule()
                )
                .overlay(Capsule().stroke(.white.opacity(0.16), lineWidth: 0.8))
            }
            .buttonStyle(.plain)
        }
    }

    private var telemetryBadge: some View {
        HStack(spacing: 6) {
            if vm.mode == .lightField {
                if let dist = vm.liveFocusDistanceMeters {
                    Text(String(format: "%.2fm", dist))
                        .foregroundStyle(leicaBrass)
                }
                Text(vm.formatFStop(vm.stereoCal.liveFStop))
                    .foregroundStyle(.white)
                Text("82mm")
                    .foregroundStyle(.white.opacity(0.65))
            } else if vm.mode == .spatial3D {
                Circle()
                    .fill(vm.isRecordingSpatialVideo ? Color.red : Color.cyan)
                    .frame(width: 6, height: 6)
                Text(vm.isRecordingSpatialVideo ? "REC 3D" : "82mm IPD")
                    .foregroundStyle(.white)
            } else {
                Circle()
                    .fill(vm.tremor.isZeroVelocitySweetSpot ? Color.green : leicaBrass)
                    .frame(width: 6, height: 6)
                Text(String(format: "14-bit • %.2f rad/s", vm.tremor.omegaRadPerSec))
                    .foregroundStyle(.white)
            }
        }
        .font(.caption2.monospaced().weight(.semibold))
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.black.opacity(0.58), in: Capsule())
        .overlay(Capsule().stroke(.white.opacity(0.12), lineWidth: 0.7))
        .lineLimit(1)
    }

    // MARK: - Bottom Leica Optical Control Dock

    private var bottomControlDock: some View {
        VStack(spacing: 10) {
            // Mode-specific optical quick ribbon
            switch vm.mode {
            case .lightField:
                lightFieldQuickRibbon
            case .spatial3D:
                spatial3DQuickRibbon
            case .rawPlus:
                rawPlusQuickRibbon
            }

            // Primary Shutter Row (Fixed-geometry 74pt shutter button!)
            HStack(alignment: .center, spacing: 24) {
                // Left: Last Capture Thumbnail (reopens Light-Field / RAW Darkroom!)
                Button {
                    vm.reopenDarkroom()
                } label: {
                    ZStack {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(Color.white.opacity(0.12))
                            .frame(width: 52, height: 52)
                        if let thumb = vm.lastThumbnail {
                            Image(decorative: thumb, scale: 1.0)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 52, height: 52)
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        } else {
                            Image(systemName: "photo.on.rectangle")
                                .font(.callout)
                                .foregroundStyle(.white.opacity(0.45))
                        }
                    }
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(vm.darkroomEngine.hasBundle || vm.bayerTelemetry != nil ? leicaBrass : .white.opacity(0.25), lineWidth: 1.2)
                    )
                }
                .buttonStyle(.plain)

                Spacer()

                // Center: Fixed-Geometry Leica Shutter Button (NEVER resizes!)
                shutterButton

                Spacer()

                // Right: Mode-matched secondary quick toggle
                trailingQuickAction
                    .frame(width: 52, height: 52)
            }
            .padding(.horizontal, 26)
            .padding(.bottom, 12)
        }
        .padding(.top, 10)
        .background(
            LinearGradient(
                colors: [.clear, .black.opacity(0.74), .black.opacity(0.92)],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea(edges: .bottom)
        )
    }

    private var shutterButton: some View {
        let isRec = (vm.mode == .spatial3D && vm.isRecordingSpatialVideo)
        return Button {
            switch vm.mode {
            case .lightField:
                vm.captureLightFieldPhoto()
            case .spatial3D:
                vm.captureSpatialPhotoDirect()
            case .rawPlus:
                vm.captureBayerRAWPlus()
            }
        } label: {
            ZStack {
                Circle()
                    .stroke(.white, lineWidth: 3.5)
                    .frame(width: 74, height: 74)

                Circle()
                    .fill(isRec ? Color.red : (vm.mode == .lightField ? Color.white : (vm.mode == .spatial3D ? Color.cyan : leicaBrass)))
                    .frame(width: 60, height: 60)

                ZStack {
                    if vm.isBusy {
                        ProgressView()
                            .tint(.black)
                    } else if vm.mode == .lightField && vm.activeCoverFillStrobe {
                        Image(systemName: "bolt.fill")
                            .font(.title3.weight(.bold))
                            .foregroundStyle(.black)
                    } else if vm.mode == .spatial3D {
                        Image(systemName: "view.3d")
                            .font(.title3.weight(.bold))
                            .foregroundStyle(.black)
                    } else if vm.mode == .rawPlus {
                        Text("RAW")
                            .font(.caption2.monospaced().weight(.black))
                            .foregroundStyle(.black)
                    }
                }
                .frame(width: 30, height: 30)
            }
            .frame(width: 74, height: 74)
        }
        .buttonStyle(.plain)
        .disabled(vm.isBusy)
    }

    @ViewBuilder
    private var trailingQuickAction: some View {
        switch vm.mode {
        case .lightField:
            Button {
                vm.toggleLiveDepthPeek()
            } label: {
                VStack(spacing: 3) {
                    Image(systemName: "square.stack.3d.up")
                        .font(.callout.weight(.semibold))
                    Text("Depth")
                        .font(.system(size: 9, weight: .semibold))
                }
                .foregroundStyle(vm.stereoCal.previewMode == .depthHeatmap ? .black : .white)
                .frame(width: 52, height: 52)
                .background(vm.stereoCal.previewMode == .depthHeatmap ? Color.cyan : Color.white.opacity(0.14), in: Circle())
            }
            .buttonStyle(.plain)

        case .spatial3D:
            Button {
                vm.toggleSpatialVideoRecording()
            } label: {
                VStack(spacing: 3) {
                    Image(systemName: vm.isRecordingSpatialVideo ? "stop.fill" : "video.fill")
                        .font(.callout.weight(.semibold))
                    Text(vm.isRecordingSpatialVideo ? "Stop" : "3D Rec")
                        .font(.system(size: 9, weight: .semibold))
                }
                .foregroundStyle(vm.isRecordingSpatialVideo ? .white : .white)
                .frame(width: 52, height: 52)
                .background(vm.isRecordingSpatialVideo ? Color.red : Color.white.opacity(0.14), in: Circle())
            }
            .buttonStyle(.plain)

        case .rawPlus:
            if let export = vm.lastExport {
                ShareLink(item: export.url) {
                    VStack(spacing: 3) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.callout.weight(.semibold))
                        Text("JXL")
                            .font(.system(size: 9, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .frame(width: 52, height: 52)
                    .background(Color.white.opacity(0.14), in: Circle())
                }
            } else {
                Button {
                    vm.bayerSettings.zeroVelocityShutter.toggle()
                } label: {
                    VStack(spacing: 3) {
                        Image(systemName: "gyroscope")
                            .font(.callout.weight(.semibold))
                        Text("Gate")
                            .font(.system(size: 9, weight: .semibold))
                    }
                    .foregroundStyle(vm.bayerSettings.zeroVelocityShutter ? .black : .white)
                    .frame(width: 52, height: 52)
                    .background(vm.bayerSettings.zeroVelocityShutter ? Color.green : Color.white.opacity(0.14), in: Circle())
                }
                .buttonStyle(.plain)
            }
        }
    }

    // MARK: - Optical Quick Ribbons

    private var lightFieldQuickRibbon: some View {
        VStack(spacing: 6) {
            // Row 1: Aperture f-stops + Active Cover Strobe + Depth Peek
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    // Active Cover Screen Strobe Fill Toggle (from #3!)
                    Button {
                        vm.activeCoverFillStrobe.toggle()
                        if vm.activeCoverFillStrobe && vm.oled.isAvailable {
                            vm.oled.isEnabled = true
                            vm.syncCoverMirrorDemand()
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: vm.activeCoverFillStrobe ? "bolt.fill" : "bolt")
                                .font(.caption2.bold())
                            Text("Active Fill")
                                .font(.caption2.weight(.semibold))
                        }
                        .foregroundStyle(vm.activeCoverFillStrobe ? .black : .white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(vm.activeCoverFillStrobe ? leicaBrass : Color.white.opacity(0.14), in: Capsule())
                    }
                    .buttonStyle(.plain)

                    // Depth Map Peek Toggle
                    Button {
                        vm.toggleLiveDepthPeek()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "square.stack.3d.up")
                                .font(.caption2.bold())
                            Text("Depth")
                                .font(.caption2.weight(.semibold))
                        }
                        .foregroundStyle(vm.stereoCal.previewMode == .depthHeatmap ? .black : .white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(vm.stereoCal.previewMode == .depthHeatmap ? Color.cyan : Color.white.opacity(0.14), in: Capsule())
                    }
                    .buttonStyle(.plain)

                    Divider().frame(height: 16).overlay(Color.white.opacity(0.25))

                    // Physical f-stop quick buttons
                    ForEach([Float(0.95), 1.2, 1.4, 2.0, 2.8, 5.6], id: \.self) { f in
                        let selected = abs(vm.stereoCal.liveFStop - f) < 0.08
                        Button {
                            vm.setLiveFStop(f)
                        } label: {
                            Text(vm.formatFStop(f))
                                .font(.caption2.monospaced().weight(.semibold))
                                .foregroundStyle(selected ? .black : .white.opacity(0.85))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 6)
                                .background(selected ? .white : Color.white.opacity(0.12), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
            }

            // Row 2: Lens Character + Optical Film Stocks
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(OpticalLensProfile.allCases) { lp in
                        let sel = vm.stereoCal.liveLensProfile == lp
                        Button {
                            vm.setLiveLensProfile(lp)
                        } label: {
                            Text(lp.shortLabel)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white.opacity(0.82))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(sel ? leicaBrass : Color.white.opacity(0.11), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }

                    Divider().frame(height: 14).overlay(Color.white.opacity(0.25))

                    ForEach(OpticalFilmStock.allCases) { st in
                        let sel = vm.stereoCal.liveFilmStock == st
                        Button {
                            vm.setLiveFilmStock(st)
                        } label: {
                            Text(st.shortLabel)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white.opacity(0.82))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(sel ? .white : Color.white.opacity(0.11), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }

    private var spatial3DQuickRibbon: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach([StereoPreviewMode.anaglyph, .depthHeatmap, .sideBySide, .dualHDR], id: \.self) { pm in
                    let sel = (vm.spatialRig == .dualSensorHDR ? .dualHDR : vm.stereoCal.previewMode) == pm
                    Button {
                        if pm == .dualHDR {
                            vm.stereoCal.previewMode = .dualHDR
                            vm.setSpatialRig(.dualSensorHDR)
                        } else {
                            vm.stereoCal.previewMode = pm
                            if vm.spatialRig != .humanIPDStereo {
                                vm.setSpatialRig(.humanIPDStereo)
                            } else {
                                vm.updateSpatialCalibration()
                            }
                        }
                    } label: {
                        Text(pm.label)
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(sel ? .black : .white.opacity(0.85))
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .background(sel ? Color.cyan : Color.white.opacity(0.14), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }

                Button {
                    vm.stereoCal.swapLeftRight.toggle()
                    vm.updateSpatialCalibration()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.left.arrow.right")
                        Text("Swap L/R")
                    }
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(vm.stereoCal.swapLeftRight ? .black : .white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(vm.stereoCal.swapLeftRight ? leicaBrass : Color.white.opacity(0.14), in: Capsule())
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 16)
        }
    }

    private var rawPlusQuickRibbon: some View {
        VStack(spacing: 6) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(BayerLensChoice.allCases) { lens in
                        let sel = vm.bayerLens == lens
                        Button {
                            vm.selectBayerLens(lens)
                        } label: {
                            Text(lens == .backWide ? "26mm Wide" : (lens == .backUltraWide ? "13mm Macro" : "23mm Outer"))
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white.opacity(0.85))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(sel ? leicaBrass : Color.white.opacity(0.14), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }

                    Divider().frame(height: 16).overlay(Color.white.opacity(0.25))

                    ForEach([1, 4, 8], id: \.self) { n in
                        let sel = vm.bayerSettings.bracketFrameCount == n
                        Button {
                            vm.bayerSettings.bracketFrameCount = n
                        } label: {
                            Text("\(n)x RAW")
                                .font(.caption2.monospaced().weight(.semibold))
                                .foregroundStyle(sel ? .black : .white.opacity(0.85))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 6)
                                .background(sel ? .white : Color.white.opacity(0.12), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }

                    Button {
                        vm.bayerSettings.zeroVelocityShutter.toggle()
                    } label: {
                        Text(vm.bayerSettings.zeroVelocityShutter ? "Zero-Vel ON" : "Zero-Vel")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(vm.bayerSettings.zeroVelocityShutter ? .black : .white)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(vm.bayerSettings.zeroVelocityShutter ? Color.green : Color.white.opacity(0.12), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 16)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(OpticalFilmStock.allCases) { st in
                        let sel = vm.bayerFilmStock == st
                        Button {
                            vm.applyBayerFilmStock(st)
                        } label: {
                            Text(st.label)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white.opacity(0.82))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(sel ? leicaBrass : Color.white.opacity(0.11), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }
}

// MARK: - Interactive Full-Screen Light-Field Darkroom

private struct LightFieldDarkroomOverlay: View {
    @Bindable var vm: DuoPhotonViewModel

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                darkroomTopBar
                    .padding(.horizontal, 14)
                    .padding(.top, 10)
                    .padding(.bottom, 6)

                darkroomPhotoCanvas

                darkroomControlDeck
            }
        }
    }

    private var darkroomTopBar: some View {
        HStack(spacing: 8) {
            Button {
                vm.closeDarkroom()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "chevron.left")
                        .font(.caption.bold())
                    Text("Camera")
                        .font(.caption.weight(.semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color.white.opacity(0.14), in: Capsule())
            }
            .buttonStyle(.plain)

            Spacer(minLength: 4)

            if let sum = vm.darkroomSummary {
                VStack(spacing: 1) {
                    HStack(spacing: 6) {
                        if let m = vm.darkroomFocusMeters {
                            Text(String(format: "%.2fm", m))
                                .foregroundStyle(leicaBrass)
                        }
                        Text(vm.darkroomSettings.fStopLabel)
                            .foregroundStyle(.white)
                        if sum.hasActiveStudioLight {
                            Image(systemName: "bolt.fill")
                                .foregroundStyle(leicaBrass)
                        }
                    }
                    .font(.caption2.monospaced().weight(.semibold))
                    Text("\(sum.captureLabel) • \(sum.depthMethodLabel)")
                        .font(.system(size: 8.5, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.6))
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.10), in: Capsule())
            }

            Spacer(minLength: 4)

            // Instant Visual Modes: 3D Tilt | Compare | Depth
            HStack(spacing: 6) {
                darkroomModeButton(
                    icon: "gyroscope",
                    label: "3D Tilt",
                    active: vm.darkroom3DTiltActive,
                    tint: .cyan
                ) {
                    vm.toggleDarkroom3DTilt()
                }

                darkroomModeButton(
                    icon: "rectangle.split.2x1",
                    label: "Wipe",
                    active: vm.darkroomCompareActive,
                    tint: leicaBrass
                ) {
                    vm.toggleDarkroomCompare()
                }

                darkroomModeButton(
                    icon: "square.stack.3d.up",
                    label: "Depth",
                    active: vm.darkroomSettings.showDepthMap,
                    tint: .purple
                ) {
                    vm.toggleDarkroomDepthView()
                }
            }
        }
    }

    private func darkroomModeButton(icon: String, label: String, active: Bool, tint: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.caption2.weight(.bold))
                Text(label)
                    .font(.caption2.weight(.semibold))
            }
            .foregroundStyle(active ? .black : .white)
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(active ? tint : Color.white.opacity(0.14), in: Capsule())
        }
        .buttonStyle(.plain)
    }

    private var darkroomPhotoCanvas: some View {
        GeometryReader { geo in
            ZStack {
                Color.black

                if let cg = vm.darkroomImage {
                    let fitted = aspectFitRect(imageWidth: cg.width, imageHeight: cg.height, in: geo.size)

                    Image(decorative: cg, scale: 1.0)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(width: geo.size.width, height: geo.size.height)

                    // Refocus brass reticle
                    if !vm.darkroom3DTiltActive && !vm.darkroomCompareActive, let ret = vm.darkroomFocusReticle {
                        let rx = fitted.minX + CGFloat(ret.x) * fitted.width
                        let ry = fitted.minY + CGFloat(ret.y) * fitted.height
                        FocusReticleView(
                            distanceMeters: vm.darkroomFocusMeters,
                            fStopLabel: vm.darkroomSettings.fStopLabel
                        )
                        .position(x: rx, y: ry)
                        .allowsHitTesting(false)
                    }

                    // 3D Tilt live guide badge
                    if vm.darkroom3DTiltActive {
                        VStack {
                            Text("Tilt Duo or drag to peer around in 2-eye 82mm 3D")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.black)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 5)
                                .background(Color.cyan, in: Capsule())
                                .padding(.top, 10)
                            Spacer()
                        }
                        .allowsHitTesting(false)
                    } else if vm.darkroomCompareActive {
                        let hx = fitted.minX + vm.darkroomCompareX * fitted.width
                        VStack {
                            HStack {
                                Text("STOCK f/1.6")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 8).padding(.vertical, 4)
                                    .background(.black.opacity(0.7), in: Capsule())
                                Spacer()
                                Text("82mm \(vm.darkroomSettings.lensProfile.shortLabel.uppercased()) • \(vm.darkroomSettings.fStopLabel)")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 8).padding(.vertical, 4)
                                    .background(.black.opacity(0.7), in: Capsule())
                            }
                            .padding(.horizontal, 16).padding(.top, 10)
                            Spacer()
                        }
                        .allowsHitTesting(false)

                        Circle()
                            .fill(leicaBrass)
                            .frame(width: 28, height: 28)
                            .overlay(Image(systemName: "arrow.left.and.right").font(.caption2.bold()).foregroundStyle(.black))
                            .position(x: hx, y: fitted.midY)
                            .allowsHitTesting(false)
                    }

                    // Interactive gesture: Tap to Refocus | Drag to Wipe | Drag to 3D Orbit
                    Color.clear
                        .contentShape(Rectangle())
                        .gesture(
                            DragGesture(minimumDistance: 0)
                                .onChanged { value in
                                    let u = Float(max(0.02, min(0.98, (value.location.x - fitted.minX) / max(1, fitted.width))))
                                    let v = Float(max(0.02, min(0.98, (value.location.y - fitted.minY) / max(1, fitted.height))))
                                    if vm.darkroom3DTiltActive {
                                        let tx = Float((value.location.x - fitted.midX) / max(1, fitted.width * 0.45))
                                        let ty = Float((value.location.y - fitted.midY) / max(1, fitted.height * 0.45))
                                        vm.setManual3DTilt(SIMD2(tx, ty))
                                    } else if vm.darkroomCompareActive {
                                        vm.updateDarkroomCompareX(CGFloat(u))
                                    } else {
                                        vm.tapDarkroomRefocus(uv: SIMD2(u, v))
                                    }
                                }
                                .onEnded { _ in
                                    if vm.darkroom3DTiltActive {
                                        vm.darkroomManualTilt = .zero
                                    }
                                }
                        )
                }
            }
        }
    }

    private var darkroomControlDeck: some View {
        VStack(spacing: 10) {
            // 4 Focused Darkroom Tabs
            HStack(spacing: 6) {
                ForEach(DarkroomTab.allCases) { tab in
                    let sel = vm.darkroomTab == tab
                    Button {
                        vm.darkroomTab = tab
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: tab.icon)
                                .font(.caption2.weight(.semibold))
                            Text(tab.rawValue)
                                .font(.caption.weight(.semibold))
                        }
                        .foregroundStyle(sel ? .black : .white.opacity(0.8))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                        .background(sel ? leicaBrass : Color.white.opacity(0.10), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 14)

            // Tab Content
            Group {
                switch vm.darkroomTab {
                case .optics:
                    opticsTabPanel
                case .studioLight:
                    studioLightTabPanel
                case .film:
                    filmTabPanel
                case .export:
                    exportTabPanel
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 12)
        }
        .padding(.top, 10)
        .background(Color(white: 0.08).ignoresSafeArea(edges: .bottom))
    }

    private var opticsTabPanel: some View {
        VStack(spacing: 10) {
            // Lens Character Strip
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 7) {
                    ForEach(OpticalLensProfile.allCases) { lp in
                        let sel = vm.darkroomSettings.lensProfile == lp
                        Button {
                            vm.darkroomSettings.lensProfile = lp
                            vm.scheduleDarkroomRender()
                        } label: {
                            Text(lp.label)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(sel ? .white : Color.white.opacity(0.12), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            // Logarithmic Photographic Aperture Slider (equal stops: f/0.95 -> f/1.4 -> f/2 -> f/2.8 -> f/4 -> f/5.6 -> f/8 -> f/16!)
            darkroomSliderRow(
                title: "Aperture",
                valueText: vm.darkroomSettings.fStopLabel,
                value: Binding(
                    get: { log2(max(0.95, min(16.0, vm.darkroomSettings.fStop))) },
                    set: { logVal in
                        vm.darkroomSettings.fStop = max(0.95, min(16.0, pow(2.0, logVal)))
                        vm.scheduleDarkroomRender()
                    }
                ),
                range: log2(0.95)...log2(16.0)
            )

            // Fine Focus Plane Slider (complementing Tap-to-Refocus!)
            if let sum = vm.darkroomSummary {
                darkroomSliderRow(
                    title: "Focus Plane (or tap photo)",
                    valueText: vm.darkroomFocusMeters.map { String(format: "%.2f m", $0) } ?? "—",
                    value: Binding(
                        get: { vm.darkroomSettings.focusDisparityPx },
                        set: { newDisp in
                            vm.darkroomSettings.focusDisparityPx = newDisp
                            let fPx = Float(max(sum.width, sum.height)) / (2.0 * tan(68.0 * .pi / 360.0))
                            vm.darkroomFocusMeters = LightFieldDarkroomEngine.disparityToMeters(
                                dispPx: newDisp, focalPx: fPx, baselineMM: sum.baselineMM
                            )
                            vm.scheduleDarkroomRender()
                        }
                    ),
                    range: min(sum.minDisparityPx, sum.maxDisparityPx - 2)...max(sum.maxDisparityPx, sum.minDisparityPx + 6)
                )
            }
        }
    }

    private var studioLightTabPanel: some View {
        VStack(spacing: 9) {
            if vm.darkroomSummary?.hasActiveStudioLight == true {
                // Instant 2-Zone Directional Light Stage Presets + Light Map Proof!
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(StudioLightPreset.allCases) { p in
                            let sel = vm.darkroomSettings.studioLightPreset == p
                            Button {
                                vm.applyStudioLightPreset(p)
                            } label: {
                                Text(p.rawValue)
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(sel ? .black : .white)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 6)
                                    .background(sel ? (p == .lightMapProof ? Color.cyan : leicaBrass) : Color.white.opacity(0.12), in: Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }

                HStack(spacing: 14) {
                    darkroomSliderRow(
                        title: "Cover Strobe Power",
                        valueText: String(format: "%.0f%%", vm.darkroomSettings.studioKeyStrength * 100),
                        value: Binding(
                            get: { vm.darkroomSettings.studioKeyStrength },
                            set: {
                                vm.darkroomSettings.studioKeyStrength = $0
                                if vm.darkroomSettings.studioLightPreset == .ambientOnly && $0 > 0.05 {
                                    vm.darkroomSettings.studioLightPreset = .studioFill
                                }
                                vm.scheduleDarkroomRender()
                            }
                        ),
                        range: 0.0...3.0
                    )

                    darkroomSliderRow(
                        title: "Left ◀ Key ▶ Right",
                        valueText: vm.darkroomSettings.studioLightBalance < -0.15
                            ? "Left"
                            : (vm.darkroomSettings.studioLightBalance > 0.15 ? "Right" : "Center"),
                        value: Binding(
                            get: { vm.darkroomSettings.studioLightBalance },
                            set: {
                                vm.darkroomSettings.studioLightBalance = $0
                                vm.scheduleDarkroomRender()
                            }
                        ),
                        range: -1.0...1.0
                    )
                }

                HStack(spacing: 14) {
                    darkroomSliderRow(
                        title: "Key Color Temp",
                        valueText: String(format: "%.0fK", vm.darkroomSettings.studioKeyKelvin),
                        value: Binding(
                            get: { vm.darkroomSettings.studioKeyKelvin },
                            set: {
                                vm.darkroomSettings.studioKeyKelvin = $0
                                if vm.darkroomSettings.studioLightPreset != .splitCinema {
                                    vm.darkroomSettings.studioRightKelvin = $0
                                }
                                vm.scheduleDarkroomRender()
                            }
                        ),
                        range: 2700...6800
                    )

                    darkroomSliderRow(
                        title: "BG Light Falloff",
                        valueText: String(format: "%.0f%%", vm.darkroomSettings.studioFalloff * 100),
                        value: Binding(
                            get: { vm.darkroomSettings.studioFalloff },
                            set: { vm.darkroomSettings.studioFalloff = $0; vm.scheduleDarkroomRender() }
                        ),
                        range: 0.0...1.0
                    )
                }
            } else {
                Text("Enable \"Active Fill\" in the viewfinder (best within 0.4–1.5m!) to lock ambient exposure and capture real physical 8x EDR Left + Right Cover-Screen studio lighting you can relight here.")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.68))
                    .frame(maxWidth: .infinity, alignment: .leading)

                darkroomSliderRow(
                    title: "Background Studio Falloff",
                    valueText: String(format: "%.0f%%", vm.darkroomSettings.studioFalloff * 100),
                    value: Binding(
                        get: { vm.darkroomSettings.studioFalloff },
                        set: { vm.darkroomSettings.studioFalloff = $0; vm.scheduleDarkroomRender() }
                    ),
                    range: 0.0...1.0
                )
            }
        }
    }

    private var filmTabPanel: some View {
        VStack(spacing: 10) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 7) {
                    ForEach(OpticalFilmStock.allCases) { st in
                        let sel = vm.darkroomSettings.filmStock == st
                        Button {
                            vm.darkroomSettings.filmStock = st
                            vm.scheduleDarkroomRender()
                        } label: {
                            Text(st.label)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(sel ? .black : .white)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(sel ? .white : Color.white.opacity(0.12), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            darkroomSliderRow(
                title: "Exposure",
                valueText: String(format: "%+.2f EV", vm.darkroomSettings.exposureEV),
                value: Binding(
                    get: { vm.darkroomSettings.exposureEV },
                    set: { vm.darkroomSettings.exposureEV = $0; vm.scheduleDarkroomRender() }
                ),
                range: -2.0...2.0
            )

            HStack(spacing: 14) {
                darkroomSliderRow(
                    title: "HDR Headroom",
                    valueText: String(format: "%.1fx", vm.darkroomSettings.hdrHeadroom),
                    value: Binding(
                        get: { vm.darkroomSettings.hdrHeadroom },
                        set: { vm.darkroomSettings.hdrHeadroom = $0; vm.scheduleDarkroomRender() }
                    ),
                    range: 1.0...4.0
                )

                darkroomSliderRow(
                    title: "Silver Grain",
                    valueText: String(format: "%.0f%%", vm.darkroomSettings.grainAmount * 100),
                    value: Binding(
                        get: { vm.darkroomSettings.grainAmount },
                        set: { vm.darkroomSettings.grainAmount = $0; vm.scheduleDarkroomRender() }
                    ),
                    range: 0.0...1.0
                )
            }
        }
    }

    private var exportTabPanel: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                Button {
                    vm.exportDarkroomHDRJXL()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "sparkles")
                        Text("Save 12-Bit HDR JXL")
                            .font(.subheadline.weight(.bold))
                    }
                    .foregroundStyle(.black)
                    .frame(maxWidth: .infinity)
                    .frame(height: 46)
                    .background(leicaBrass, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(vm.isBusy)

                Button {
                    vm.exportDarkroomSpatialPhoto()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "view.3d")
                        Text("Spatial HEIC")
                            .font(.subheadline.weight(.bold))
                    }
                    .foregroundStyle(.black)
                    .frame(maxWidth: .infinity)
                    .frame(height: 46)
                    .background(Color.cyan, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(vm.isBusy)
            }

            HStack(spacing: 10) {
                Button {
                    vm.exportDarkroomDepthMap()
                } label: {
                    Text("Save Depth Map (JXL)")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .frame(height: 36)
                        .background(Color.white.opacity(0.14), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(vm.isBusy)

                if let exp = vm.lastExport {
                    ShareLink(item: exp.url) {
                        HStack(spacing: 5) {
                            Image(systemName: "square.and.arrow.up")
                            Text("Share \(exp.sizeString)")
                        }
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .frame(height: 36)
                        .background(Color.white.opacity(0.14), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                }
            }
        }
    }

    private func darkroomSliderRow(title: String, valueText: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        VStack(spacing: 2) {
            HStack {
                Text(title)
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(.white.opacity(0.75))
                Spacer()
                Text(valueText)
                    .font(.caption2.monospaced().weight(.semibold))
                    .foregroundStyle(leicaBrass)
            }
            Slider(value: value, in: range)
                .tint(leicaBrass)
        }
    }
}

// MARK: - Interactive 14-Bit RAW+ JXL Darkroom

private struct RawPlusDarkroomOverlay: View {
    @Bindable var vm: DuoPhotonViewModel

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 0) {
                HStack {
                    Button {
                        vm.rawDarkroomOpen = false
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "chevron.left").font(.caption.bold())
                            Text("Camera").font(.caption.weight(.semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12).padding(.vertical, 7)
                        .background(Color.white.opacity(0.14), in: Capsule())
                    }
                    .buttonStyle(.plain)

                    Spacer()

                    if let tel = vm.bayerTelemetry {
                        VStack(spacing: 1) {
                            Text("\(tel.frameCount)x 14-bit • \(tel.exportResult.formatLabel) • \(tel.exportResult.sizeString)")
                                .font(.caption2.monospaced().weight(.semibold))
                                .foregroundStyle(leicaBrass)
                            Text(tel.releaseNote)
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.6))
                        }
                    }

                    Spacer()

                    if vm.rawBeforeImage != nil {
                        Button {
                            vm.rawCompareActive.toggle()
                        } label: {
                            Text("Compare")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(vm.rawCompareActive ? .black : .white)
                                .padding(.horizontal, 10).padding(.vertical, 6)
                                .background(vm.rawCompareActive ? leicaBrass : Color.white.opacity(0.14), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.top, 10)
                .padding(.bottom, 6)

                // Physically upright Developed 14-bit HDR Preview (zero rotation glitches!)
                GeometryReader { geo in
                    ZStack {
                        Color.black
                        if let tel = vm.bayerTelemetry {
                            let fitted = aspectFitRect(imageWidth: tel.previewImage.width, imageHeight: tel.previewImage.height, in: geo.size)

                            Image(decorative: tel.previewImage, scale: 1.0)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(width: geo.size.width, height: geo.size.height)

                            if vm.rawCompareActive, let before = vm.rawBeforeImage {
                                let splitX = fitted.minX + fitted.width * vm.rawCompareX
                                Image(decorative: before, scale: 1.0)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: fitted.width, height: fitted.height)
                                    .clipped()
                                    .position(x: fitted.midX, y: fitted.midY)
                                    .mask(
                                        HStack(spacing: 0) {
                                            Rectangle().frame(width: splitX)
                                            Spacer(minLength: 0)
                                        }
                                    )
                                    .allowsHitTesting(false)

                                Rectangle()
                                    .fill(leicaBrass)
                                    .frame(width: 2, height: fitted.height)
                                    .position(x: splitX, y: fitted.midY)
                                    .allowsHitTesting(false)

                                Color.clear
                                    .contentShape(Rectangle())
                                    .gesture(
                                        DragGesture(minimumDistance: 0)
                                            .onChanged { v in
                                                vm.rawCompareX = max(0.05, min(0.95, (v.location.x - fitted.minX) / max(1, fitted.width)))
                                            }
                                    )
                            }
                        }
                    }
                }

                // Live Optical RAW Develop Controls
                VStack(spacing: 10) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 7) {
                            ForEach(OpticalFilmStock.allCases) { st in
                                let sel = vm.bayerFilmStock == st
                                Button {
                                    vm.applyBayerFilmStock(st)
                                } label: {
                                    Text(st.label)
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(sel ? .black : .white)
                                        .padding(.horizontal, 11).padding(.vertical, 6)
                                        .background(sel ? leicaBrass : Color.white.opacity(0.12), in: Capsule())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }

                    HStack(spacing: 14) {
                        VStack(spacing: 2) {
                            HStack {
                                Text("Exposure").font(.caption2).foregroundStyle(.white.opacity(0.75))
                                Spacer()
                                Text(String(format: "%+.2f EV", vm.bayerSettings.exposureEV))
                                    .font(.caption2.monospaced()).foregroundStyle(leicaBrass)
                            }
                            Slider(value: Binding(
                                get: { vm.bayerSettings.exposureEV },
                                set: { vm.bayerSettings.exposureEV = $0; vm.scheduleBayerRedevelop() }
                            ), in: -2.0...2.0).tint(leicaBrass)
                        }

                        VStack(spacing: 2) {
                            HStack {
                                Text("HDR Headroom").font(.caption2).foregroundStyle(.white.opacity(0.75))
                                Spacer()
                                Text(String(format: "%.1fx", vm.bayerSettings.hdrHeadroom))
                                    .font(.caption2.monospaced()).foregroundStyle(leicaBrass)
                            }
                            Slider(value: Binding(
                                get: { vm.bayerSettings.hdrHeadroom },
                                set: { vm.bayerSettings.hdrHeadroom = $0; vm.scheduleBayerRedevelop() }
                            ), in: 1.0...4.0).tint(leicaBrass)
                        }
                    }

                    HStack(spacing: 10) {
                        Button {
                            vm.redevelopBayer(saveToPhotos: true)
                        } label: {
                            HStack(spacing: 6) {
                                if vm.isBusy { ProgressView().tint(.black) }
                                Text(vm.isBusy ? "Developing..." : "Save 12-Bit HDR JXL")
                                    .font(.subheadline.weight(.bold))
                            }
                            .foregroundStyle(.black)
                            .frame(maxWidth: .infinity).frame(height: 44)
                            .background(leicaBrass, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isBusy)

                        if let exp = vm.lastExport {
                            ShareLink(item: exp.url) {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.subheadline.weight(.bold))
                                    .foregroundStyle(.white)
                                    .frame(width: 44, height: 44)
                                    .background(Color.white.opacity(0.16), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            }
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
                .background(Color(white: 0.08).ignoresSafeArea(edges: .bottom))
            }
        }
    }
}

// MARK: - Cover Screen Studio Popover Sheet (from #3!)

private struct CoverStudioSheet: View {
    @Bindable var vm: DuoPhotonViewModel

    var body: some View {
        NavigationStack {
            List {
                Section("Duo Outer Cover Screen") {
                    Toggle("Enable Cover Studio Monitor", isOn: Binding(
                        get: { vm.oled.isEnabled },
                        set: { _ in vm.toggleCoverEnabled() }
                    ))
                    .tint(leicaBrass)

                    Toggle("Active Cover Fill Strobe (Post-Capture Relight)", isOn: $vm.activeCoverFillStrobe)
                        .tint(leicaBrass)

                    Toggle("Shutter-Sync 8x EDR Flash Pulse", isOn: $vm.oled.shutterSyncFlash)
                        .tint(leicaBrass)

                    Toggle("Show Subject Eye-Line Cue", isOn: $vm.oled.showGazeGuide)
                        .tint(leicaBrass)
                }

                Section("8x EDR Catchlight Presets") {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), spacing: 8)], spacing: 8) {
                        ForEach(CoverStudioPreset.allCases) { p in
                            let sel = vm.coverPreset == p
                            Button {
                                vm.applyCoverPreset(p)
                            } label: {
                                Text(p.rawValue)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(sel ? .black : .white)
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .background(sel ? leicaBrass : Color.white.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.vertical, 4)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("EDR Brightness Boost")
                            Spacer()
                            Text(String(format: "%.1fx (max %.1fx)", vm.oled.edrBoost, max(1.0, vm.oled.potentialEDRHeadroom)))
                                .font(.caption.monospaced())
                                .foregroundStyle(leicaBrass)
                        }
                        Slider(value: $vm.oled.edrBoost, in: 1.0...Float(max(2.0, vm.oled.potentialEDRHeadroom)))
                            .tint(leicaBrass)
                    }

                    Picker("Color Temp Mode", selection: $vm.oled.kelvinMode) {
                        ForEach(CoverKelvinMode.allCases) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)

                    if vm.oled.kelvinMode == .manual {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("Catchlight Color Temp")
                                Spacer()
                                Text(String(format: "%.0fK", vm.oled.kelvin))
                                    .font(.caption.monospaced())
                                    .foregroundStyle(leicaBrass)
                            }
                            Slider(value: $vm.oled.kelvin, in: 2700...7000)
                                .tint(leicaBrass)
                        }
                    }
                }

                Section("Cover Text Orientation") {
                    Picker("Rotation", selection: $vm.oled.coverRotationOverride) {
                        ForEach(CoverRotationOverride.allCases) { r in
                            Text(r.label).tag(r)
                        }
                    }
                    .pickerStyle(.segmented)

                    Text(vm.oled.coverOrientationDebug)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Cover Screen Studio")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { vm.showingCoverPopover = false }
                }
            }
        }
    }
}

// MARK: - Leica Focus Reticle & Geometry Helpers

private struct FocusReticleView: View {
    let distanceMeters: Float?
    let fStopLabel: String

    var body: some View {
        VStack(spacing: 4) {
            ZStack {
                Circle()
                    .stroke(leicaBrass, lineWidth: 1.6)
                    .frame(width: 58, height: 58)
                Circle()
                    .fill(leicaBrass)
                    .frame(width: 4, height: 4)
            }
            if let d = distanceMeters {
                Text(String(format: "%.2fm • %@", d, fStopLabel))
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(.black)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(leicaBrass, in: Capsule())
            }
        }
        .shadow(color: .black.opacity(0.6), radius: 4)
    }
}

private func aspectFitRect(imageWidth: Int, imageHeight: Int, in container: CGSize) -> CGRect {
    guard imageWidth > 0, imageHeight > 0, container.width > 0, container.height > 0 else {
        return CGRect(origin: .zero, size: container)
    }
    let imgAspect = CGFloat(imageWidth) / CGFloat(imageHeight)
    let viewAspect = container.width / container.height
    if imgAspect > viewAspect {
        let w = container.width
        let h = w / imgAspect
        return CGRect(x: 0, y: (container.height - h) * 0.5, width: w, height: h)
    } else {
        let h = container.height
        let w = h * imgAspect
        return CGRect(x: (container.width - w) * 0.5, y: 0, width: w, height: h)
    }
}
