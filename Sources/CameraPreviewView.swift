import AVFoundation
import SwiftUI
import UIKit

/// Persistent AVCaptureVideoPreviewLayer host that uses Apple's AVCaptureDevice.RotationCoordinator
/// so camera preview stays horizon-level on iPhone Duo across fold/unfold and screen rotations without stalling.
struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession
    let device: AVCaptureDevice?

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.backgroundColor = .black
        view.previewLayer.videoGravity = .resizeAspectFill
        view.attach(session: session, device: device)
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        uiView.attach(session: session, device: device)
    }

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

        private weak var attachedSession: AVCaptureSession?
        private weak var attachedDevice: AVCaptureDevice?
        private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
        private var previewAngleObservation: NSKeyValueObservation?
        private var lastAppliedAngle: CGFloat?

        func attach(session: AVCaptureSession, device: AVCaptureDevice?) {
            if attachedSession !== session {
                attachedSession = session
                previewLayer.session = session
                lastAppliedAngle = nil
            }
            if attachedDevice !== device {
                attachedDevice = device
                rebuildRotationCoordinator(for: device)
            }
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            if window != nil {
                applyPreviewRotation()
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            if window != nil {
                applyPreviewRotation()
            }
        }

        private func rebuildRotationCoordinator(for device: AVCaptureDevice?) {
            previewAngleObservation?.invalidate()
            previewAngleObservation = nil
            rotationCoordinator = nil
            lastAppliedAngle = nil

            guard let device else { return }
            let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
            rotationCoordinator = coordinator
            previewAngleObservation = coordinator.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.initial, .new]) { [weak self] _, _ in
                Task { @MainActor in
                    self?.applyPreviewRotation()
                }
            }
        }

        @MainActor
        private func applyPreviewRotation() {
            guard let coordinator = rotationCoordinator,
                  let conn = previewLayer.connection else { return }
            let angle = coordinator.videoRotationAngleForHorizonLevelPreview
            if lastAppliedAngle == angle { return }
            if conn.isVideoRotationAngleSupported(angle) {
                conn.videoRotationAngle = angle
                lastAppliedAngle = angle
            }
        }
    }
}
