# DuoPhoton

Computational optics and dual-wing camera app for iPhone Duo, built entirely with public iOS 27 frameworks (`AVFoundation`, `Metal`, `Vision`, `CoreImage`, `ImageIO`, `CoreMotion`, `VideoToolbox`, `SwiftUI`).

## Capabilities

- **82 mm Dual-Wing Optical Light-Field (`Light-Field`)**: Captures simultaneous 10–12 MP Deep Fusion stereo frames from the Back Wide and Outer Ultra-Wide cameras across Duo's unfolded wings, solves dense 2D stereo optical flow (`VNGenerateOpticalFlowRequest` Rev 2) fused with hair-strand foreground matting (`VNGenerateForegroundInstanceMaskRequest`), and renders 3-pass zero-halo linear-HDR optical bokeh (Leica Noctilux, Hasselblad, Anamorphic 2x, Petzval, and 7-Blade Iris), interactive post-capture refocus, 2-eye gyro 3D parallax tilt, and 12-bit HDR JPEG XL / Spatial HEIC export.
- **Human-IPD Spatial 3D (`Spatial 3D`)**: Live zero-copy `CAMetalLayer` stereo preview (Anaglyph, Depth, Side-by-Side, and disparity-aligned Dual-Sensor HDR), simultaneous 10–12 MP Apple Spatial Photo HEIC capture, and real-time MV-HEVC Spatial Video recording via `AVAssetWriterInput.TaggedPixelBufferGroupReceiver`.
- **14-Bit Linear RAW+ JXL (`RAW+ JXL`)**: Captures OIS-stabilized 14-bit Bayer RAW brackets (`bgg4` / `rgg4`) with optional 100 Hz IMU zero-velocity tremor shutter gating, decodes in zero-boost pure-linear Extended Display P3 via `CIRAWFilter`, aligns and stacks on GPU in Metal, and develops optical film stocks into 12-bit HDR JPEG XL with ISO 21496-1 Gain Maps.
- **Cover Screen Light Stage & Subject Mirror**: Drives Duo's outer OLED via `CameraCaptureAccessory` in `rgba16Float` Extended Linear Display P3 for isotropic 8x EDR studio catchlights (ring, octabox, twin strips), a gravity-upright mirrored subject monitor, and an ambient-locked 2-zone directional (left/right) active strobe burst for post-capture relighting.

## Project Layout

- `Sources/DuoPhotonApp.swift`, `Sources/ContentView.swift`, `Sources/DuoPhotonViewModel.swift`: SwiftUI camera HUD, Light-Field and RAW+ darkrooms, and Cover Studio controls.
- `Sources/SpatialMultiCamEngine.swift`: `AVCaptureMultiCamSession` dual-wing capture, dynamic FOV scale matching, live 4 Hz Census+SGM rangefinder, orientation-aware hardware VCM tap-to-focus, and ambient-locked 2-zone Cover Screen strobe capture.
- `Sources/LightFieldDarkroomEngine.swift`: Neural Engine stereo optical flow and foreground matting fusion, 3-pass cinema bokeh, 2-zone relighting, 2-eye 3D tilt, and 4-path Metal SGM fallback.
- `Sources/BayerMFSREngine.swift`: 14-bit Bayer bracket capture, pure-linear `CIRAWFilter` decode, GPU tile alignment and stacking, and film development.
- `Sources/OuterOLEDEmitter.swift`: `CameraCaptureAccessory` EDR Metal emitter and `UIHingeInteraction` tracker.
- `Sources/MetalLiveCanvasView.swift`, `Sources/CameraPreviewView.swift`: Zero-copy `CAMetalLayer` Extended Linear Display P3 viewfinder and `AVCaptureVideoPreviewLayer` host.
- `Sources/MediaExportEngine.swift`: HDR JPEG XL / ISO GainMap, Spatial HEIC, and MV-HEVC writers.
- `Sources/SensorPhysicsHub.swift`: 100 Hz CoreMotion IMU ring buffer, zero-velocity shutter gating, and photometric metering.
- `Sources/MetalContext.swift`, `Sources/Shaders.metal`: Metal compute and render pipelines.
- `Resources/Assets.xcassets`: Universal 1024x1024 `AppIcon` asset catalog.

## Building

Requires Xcode 27.1 (iOS 27.1 SDK) and [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```zsh
xcodegen generate
```

Open `DuoPhoton.xcodeproj` in Xcode, choose your signing team under **Signing & Capabilities**, and run on an iPhone Duo. For an unsigned command-line Release archive:

```zsh
xcodebuild archive \
  -project DuoPhoton.xcodeproj \
  -scheme DuoPhoton \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -archivePath build/DuoPhoton.xcarchive \
  CODE_SIGNING_ALLOWED=NO
```
