import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import Metal
import simd

final class MetalContext: @unchecked Sendable {
    static let shared = MetalContext()

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let library: MTLLibrary
    let ciContext: CIContext

    let tileAlignPipeline: MTLComputePipelineState
    let linearRGBToHalfLumaPipeline: MTLComputePipelineState
    let linearBurstAccumPipeline: MTLComputePipelineState
    let linearOpticalFilmDevelopPipeline: MTLComputePipelineState
    let yuvToBGRAPipeline: MTLComputePipelineState
    let stereoRectifyPipeline: MTLComputePipelineState
    let stereoRectifyBGRAPipeline: MTLComputePipelineState
    let stereoCompositePipeline: MTLComputePipelineState
    let stereoCensusEncodePipeline: MTLComputePipelineState
    let stereoSGMCostVolumePipeline: MTLComputePipelineState
    let stereoSGMPathAggregatePipeline: MTLComputePipelineState
    let stereoSGMResolvePipeline: MTLComputePipelineState
    let guidedDisparityUpsamplePipeline: MTLComputePipelineState
    let computeLinearLightDeltaPipeline: MTLComputePipelineState
    let lightFieldMasterRenderPipeline: MTLComputePipelineState
    let lightField3DParallaxPipeline: MTLComputePipelineState
    let fuseOpticalFlowAndMattePipeline: MTLComputePipelineState
    let bokehBuildInpaintedLayersPipeline: MTLComputePipelineState
    let bokehDenseOpticalConvolvePipeline: MTLComputePipelineState
    let bokehFinalCompositeAndFilmPipeline: MTLComputePipelineState
    let edrRenderPipeline: MTLRenderPipelineState
    let liveViewportPipeline: MTLRenderPipelineState

    private let textureCacheLock = NSLock()
    private var textureCache: CVMetalTextureCache?

    private init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue(),
              let lib = dev.makeDefaultLibrary() else {
            fatalError("Metal device or default shader library unavailable")
        }
        self.device = dev
        self.commandQueue = queue
        self.library = lib
        self.ciContext = CIContext(mtlDevice: dev, options: [
            .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!,
            .workingFormat: CIFormat.RGBAh
        ])

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
        self.textureCache = cache

        func makeCompute(_ name: String) -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                fatalError("Missing Metal kernel: \(name)")
            }
            return try! dev.makeComputePipelineState(function: fn)
        }

        tileAlignPipeline = makeCompute("tileAlignSearch")
        linearRGBToHalfLumaPipeline = makeCompute("linearRGBToHalfLuma")
        linearBurstAccumPipeline = makeCompute("linearBurstAccum")
        linearOpticalFilmDevelopPipeline = makeCompute("linearOpticalFilmDevelop")
        yuvToBGRAPipeline = makeCompute("yuvToBGRA")
        stereoRectifyPipeline = makeCompute("stereoRectifyPair")
        stereoRectifyBGRAPipeline = makeCompute("stereoRectifyBGRA")
        stereoCompositePipeline = makeCompute("stereoCompositePreview")
        stereoCensusEncodePipeline = makeCompute("stereoCensusEncode")
        stereoSGMCostVolumePipeline = makeCompute("stereoSGMCostVolume")
        stereoSGMPathAggregatePipeline = makeCompute("stereoSGMPathAggregate")
        stereoSGMResolvePipeline = makeCompute("stereoSGMResolveAndLRFill")
        guidedDisparityUpsamplePipeline = makeCompute("guidedDisparityUpsample")
        computeLinearLightDeltaPipeline = makeCompute("computeLinearLightDelta")
        lightFieldMasterRenderPipeline = makeCompute("lightFieldMasterRender")
        lightField3DParallaxPipeline = makeCompute("lightField3DParallax")
        fuseOpticalFlowAndMattePipeline = makeCompute("fuseOpticalFlowAndMatte")
        bokehBuildInpaintedLayersPipeline = makeCompute("bokehBuildInpaintedLayers")
        bokehDenseOpticalConvolvePipeline = makeCompute("bokehDenseOpticalConvolve")
        bokehFinalCompositeAndFilmPipeline = makeCompute("bokehFinalCompositeAndFilm")

        let rDesc = MTLRenderPipelineDescriptor()
        rDesc.vertexFunction = lib.makeFunction(name: "edr_oled_vs")
        rDesc.fragmentFunction = lib.makeFunction(name: "edr_oled_fs")
        rDesc.colorAttachments[0].pixelFormat = .rgba16Float
        rDesc.colorAttachments[0].isBlendingEnabled = true
        rDesc.colorAttachments[0].sourceRGBBlendFactor = .one
        rDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        rDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        rDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        edrRenderPipeline = try! dev.makeRenderPipelineState(descriptor: rDesc)

        let vpDesc = MTLRenderPipelineDescriptor()
        vpDesc.vertexFunction = lib.makeFunction(name: "live_viewport_vs")
        vpDesc.fragmentFunction = lib.makeFunction(name: "live_viewport_fs")
        vpDesc.colorAttachments[0].pixelFormat = .rgba16Float
        liveViewportPipeline = try! dev.makeRenderPipelineState(descriptor: vpDesc)
    }

    func makeTexture(from pixelBuffer: CVPixelBuffer, pixelFormat: MTLPixelFormat, planeIndex: Int = 0) -> MTLTexture? {
        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }
        guard let cache = textureCache else { return nil }
        let width = planeIndex == 0 && CVPixelBufferGetPlaneCount(pixelBuffer) == 0
            ? CVPixelBufferGetWidth(pixelBuffer)
            : CVPixelBufferGetWidthOfPlane(pixelBuffer, planeIndex)
        let height = planeIndex == 0 && CVPixelBufferGetPlaneCount(pixelBuffer) == 0
            ? CVPixelBufferGetHeight(pixelBuffer)
            : CVPixelBufferGetHeightOfPlane(pixelBuffer, planeIndex)
        var cvTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            pixelFormat,
            width,
            height,
            planeIndex,
            &cvTex
        )
        guard status == kCVReturnSuccess, let cvTex else { return nil }
        return CVMetalTextureGetTexture(cvTex)
    }

    func flushTextureCache() {
        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    func makeEmptyTexture(width: Int, height: Int, format: MTLPixelFormat, usage: MTLTextureUsage = [.shaderRead, .shaderWrite]) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = .shared
        return device.makeTexture(descriptor: desc)
    }

    /// Creates a 16-bit floating-point Extended Linear Display P3 CGImage from an `rgba16Float` Metal texture.
    func makeHDRCGImage(from texture: MTLTexture) -> CGImage? {
        guard let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3),
              let ciImg = CIImage(mtlTexture: texture, options: [.colorSpace: cs]) else {
            return nil
        }
        // Flip vertically because Metal texture row 0 is top-left while CIImage origin is bottom-left
        let flipped = ciImg.transformed(by: CGAffineTransform(scaleX: 1, y: -1)
            .translatedBy(x: 0, y: -CGFloat(texture.height)))
        return ciContext.createCGImage(
            flipped,
            from: CGRect(x: 0, y: 0, width: texture.width, height: texture.height),
            format: .RGBAh,
            colorSpace: cs
        )
    }

    /// Creates an 8-bit Display P3 CGImage, applying the Display P3 OETF when `isLinear` is true.
    func makeDisplayCGImage(from texture: MTLTexture, isLinear: Bool = false) -> CGImage? {
        guard let dstCS = CGColorSpace(name: CGColorSpace.displayP3),
              let srcCS = isLinear ? CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) : dstCS,
              let ciImg = CIImage(mtlTexture: texture, options: [.colorSpace: srcCS]) else {
            return nil
        }
        let flipped = ciImg.transformed(by: CGAffineTransform(scaleX: 1, y: -1)
            .translatedBy(x: 0, y: -CGFloat(texture.height)))
        return ciContext.createCGImage(
            flipped,
            from: CGRect(x: 0, y: 0, width: texture.width, height: texture.height),
            format: .RGBA8,
            colorSpace: dstCS
        )
    }

    func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        encoder.setComputePipelineState(pipeline)
        let w = min(pipeline.threadExecutionWidth, max(1, width))
        let h = max(1, min(pipeline.maxTotalThreadsPerThreadgroup / w, height))
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadsPerGroup)
    }
}
