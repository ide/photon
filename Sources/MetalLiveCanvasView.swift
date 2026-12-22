import Metal
import QuartzCore
import SwiftUI
import UIKit

private struct LiveViewportUniformsGPU {
    var scaleX: Float
    var scaleY: Float
    var isLinear: UInt32
    var pad0: UInt32
}

/// Zero-copy 60fps Extended Linear Display P3 CAMetalLayer presenter:
/// Displays GPU MTLTextures directly onto Duo's OLED without CPU CGImage readback or SwiftUI stalls!
final class LiveMetalSurfaceHost: @unchecked Sendable {
    private let lock = NSLock()
    private weak var metalLayer: CAMetalLayer?
    private var drawableSize: CGSize = .zero
    private let metal = MetalContext.shared
    private var lastReportedSize: (Int, Int) = (0, 0)
    var onFrameSizeChange: (@Sendable (Int, Int) -> Void)?

    func attach(layer: CAMetalLayer, drawableSize: CGSize) {
        lock.lock()
        self.metalLayer = layer
        self.drawableSize = drawableSize
        lock.unlock()
    }

    func updateDrawableSize(_ size: CGSize) {
        lock.lock()
        self.drawableSize = size
        lock.unlock()
    }

    func detach(layer: CAMetalLayer) {
        lock.lock()
        if self.metalLayer === layer {
            self.metalLayer = nil
        }
        lock.unlock()
    }

    /// Encodes a zero-copy aspect-fit blit onto the active CAMetalLayer inside the caller's existing GPU command buffer!
    /// Sharing the command buffer eliminates cross-frame races on reusable textures / CVPixelBufferPool IOSurfaces.
    func encodePresent(texture: MTLTexture, isLinear: Bool, into cmd: MTLCommandBuffer) {
        let (layer, dSize) = lock.withLock { (metalLayer, drawableSize) }
        guard let layer, dSize.width >= 2, dSize.height >= 2 else { return }

        let tw = texture.width
        let th = texture.height
        if tw > 0 && th > 0 {
            let changed: Bool = lock.withLock {
                if lastReportedSize.0 != tw || lastReportedSize.1 != th {
                    lastReportedSize = (tw, th)
                    return true
                }
                return false
            }
            if changed {
                onFrameSizeChange?(tw, th)
            }
        }

        guard let drawable = layer.nextDrawable() else { return }

        let dw = Float(drawable.texture.width)
        let dh = Float(drawable.texture.height)
        let texAspect = Float(tw) / max(1.0, Float(th))
        let viewAspect = dw / max(1.0, dh)

        let scaleX: Float
        let scaleY: Float
        if texAspect > viewAspect {
            scaleX = 1.0
            scaleY = texAspect / max(0.01, viewAspect)
        } else {
            scaleX = viewAspect / max(0.01, texAspect)
            scaleY = 1.0
        }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
            enc.setRenderPipelineState(metal.liveViewportPipeline)
            enc.setFragmentTexture(texture, index: 0)
            var u = LiveViewportUniformsGPU(
                scaleX: scaleX,
                scaleY: scaleY,
                isLinear: isLinear ? 1 : 0,
                pad0: 0
            )
            enc.setFragmentBytes(&u, length: MemoryLayout<LiveViewportUniformsGPU>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        cmd.present(drawable)
    }
}

struct MetalLiveCanvasView: UIViewRepresentable {
    let host: LiveMetalSurfaceHost

    func makeUIView(context: Context) -> MetalCanvasUIView {
        let v = MetalCanvasUIView()
        v.host = host
        return v
    }

    func updateUIView(_ uiView: MetalCanvasUIView, context: Context) {
        uiView.host = host
        uiView.syncLayerSize()
    }

    static func dismantleUIView(_ uiView: MetalCanvasUIView, coordinator: ()) {
        if let ml = uiView.layer as? CAMetalLayer {
            uiView.host?.detach(layer: ml)
        }
    }

    final class MetalCanvasUIView: UIView {
        override class var layerClass: AnyClass { CAMetalLayer.self }
        var host: LiveMetalSurfaceHost? {
            didSet { syncLayerSize() }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            setup()
        }

        required init?(coder: NSCoder) {
            super.init(coder: coder)
            setup()
        }

        private func setup() {
            backgroundColor = .black
            isOpaque = true
            guard let ml = layer as? CAMetalLayer else { return }
            ml.device = MetalContext.shared.device
            ml.pixelFormat = .rgba16Float
            ml.wantsExtendedDynamicRangeContent = true
            ml.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
            ml.framebufferOnly = true
            ml.maximumDrawableCount = 3
            ml.allowsNextDrawableTimeout = true
            ml.presentsWithTransaction = false
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            if window != nil {
                syncLayerSize()
            } else if let ml = layer as? CAMetalLayer {
                host?.detach(layer: ml)
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            syncLayerSize()
        }

        func syncLayerSize() {
            guard bounds.width > 0, bounds.height > 0,
                  let ml = layer as? CAMetalLayer else { return }
            let scale = window?.screen.scale ?? 3.0
            let target = CGSize(
                width: max(2, (bounds.width * scale).rounded()),
                height: max(2, (bounds.height * scale).rounded())
            )
            if ml.contentsScale != scale || ml.drawableSize != target {
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                ml.contentsScale = scale
                ml.drawableSize = target
                CATransaction.commit()
            }
            host?.attach(layer: ml, drawableSize: target)
        }
    }
}
