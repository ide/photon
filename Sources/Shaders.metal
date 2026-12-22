#include <metal_stdlib>
using namespace metal;

// ============================================================================
// MARK: - 1. Shared Color, Noise, YUV & Film Science Utilities
// ============================================================================

inline float hash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float3 sampleYUV(
    texture2d<float, access::sample> yTex,
    texture2d<float, access::sample> cbcrTex,
    sampler s,
    float2 uv
) {
    float y = yTex.sample(s, uv).r;
    float2 cbcr = cbcrTex.sample(s, uv).rg - float2(0.5f, 0.5f);
    float r = y + 1.5748f * cbcr.y;
    float g = y - 0.1873f * cbcr.x - 0.4681f * cbcr.y;
    float b = y + 1.8556f * cbcr.x;
    return saturate(float3(r, g, b));
}

inline float3 turboColormap(float t) {
    t = saturate(t);
    float3 c0 = float3(0.114f, 0.047f, 0.333f);
    float3 c1 = float3(0.118f, 0.616f, 0.855f);
    float3 c2 = float3(0.651f, 0.902f, 0.255f);
    float3 c3 = float3(0.980f, 0.431f, 0.098f);
    if (t < 0.33f) return mix(c0, c1, t / 0.33f);
    if (t < 0.66f) return mix(c1, c2, (t - 0.33f) / 0.33f);
    return mix(c2, c3, (t - 0.66f) / 0.34f);
}

inline float3 applySharedFilmColor(float3 linP3, uint stock) {
    float3 c = max(float3(0.0f), linP3);
    float luma = max(1e-6f, dot(c, float3(0.22897f, 0.69174f, 0.07929f)));
    if (stock == 1u) {
        // Kodak Portra 400: warm skin tones and lifted shadows
        float3x3 portraMat = float3x3(
            float3(1.06f, 0.03f, -0.02f),
            float3(-0.02f, 1.01f, 0.02f),
            float3(-0.04f, -0.02f, 0.93f)
        );
        c = max(float3(0.0f), portraMat * c);
        c += float3(0.011f, 0.008f, 0.005f) * exp(-luma * 6.0f);
    } else if (stock == 2u) {
        // CineStill 800T: cool tungsten shadow cast and cinema midtones
        float3x3 cineMat = float3x3(
            float3(1.02f, -0.02f, 0.02f),
            float3(-0.01f, 1.03f, 0.02f),
            float3(0.03f, 0.04f, 1.08f)
        );
        c = max(float3(0.0f), cineMat * c);
        c += float3(0.002f, 0.008f, 0.014f) * exp(-luma * 7.5f);
    } else if (stock == 3u) {
        // Leica Monochrom: red-weighted portrait luminance and silver contrast
        float mono = dot(c, float3(0.36f, 0.56f, 0.08f));
        mono = pow(max(0.0f, mono), 1.08f) * 1.08f;
        c = float3(mono);
    } else if (stock == 4u) {
        // Fuji Velvia 50: saturated slide-film color and contrast
        float3 satC = mix(float3(luma), c, 1.26f);
        c = max(float3(0.0f), pow(max(satC, 0.0f), 1.05f) * 1.04f);
    }
    return c;
}

inline float3 applyOpticalFilmStock(float3 linP3, uint stock, float hdrHeadroom, float2 gid, float grainAmount) {
    float3 c = applySharedFilmColor(linP3, stock);

    // Smooth highlight rolloff into Extended Linear Display P3 HDR headroom
    float l2 = max(1e-6f, dot(c, float3(0.22897f, 0.69174f, 0.07929f)));
    float peak = max(1.0f, hdrHeadroom);
    float shoulder = (stock == 1u) ? 0.65f : 0.48f;
    float mappedL = l2 / (1.0f + shoulder * max(0.0f, l2 - 0.58f) / peak);
    mappedL = min(mappedL, peak);
    float3 outC = c * (mappedL / l2);

    float satRoll = smoothstep(peak * 0.62f, peak, mappedL) * 0.24f;
    outC = mix(outC, float3(mappedL), satRoll);

    float effGrain = (stock == 3u) ? max(grainAmount, 0.35f) : grainAmount;
    if (effGrain > 0.001f) {
        float n = (hash12(gid) + hash12(gid + 19.7f) - 1.0f);
        float sigma = sqrt(clamp(mappedL, 0.005f, 1.4f)) * (1.0f - smoothstep(0.85f, peak, mappedL));
        outC = max(float3(0.0f), outC + float3(n * sigma * effGrain * 0.048f));
    }
    return outC;
}

kernel void yuvToBGRA(
    texture2d<float, access::sample> yTex [[texture(0)]],
    texture2d<float, access::sample> cbcrTex [[texture(1)]],
    texture2d<float, access::write> outBGRA [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outBGRA.get_width();
    uint h = outBGRA.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 rgb = sampleYUV(yTex, cbcrTex, s, uv);
    outBGRA.write(float4(rgb, 1.0f), gid);
}

// ============================================================================
// MARK: - 2. Pure-Linear 14-Bit RAW Burst Alignment, Stacking & Film Develop
// ============================================================================

struct TileAlignParams {
    uint rawWidth;
    uint rawHeight;
    uint tileGridW;
    uint tileGridH;
};

/// Coarse-to-fine 16x16 tile block matching with parabolic sub-pixel refinement (half-res -> full-res px).
kernel void tileAlignSearch(
    texture2d<float, access::read> refLuma [[texture(0)]],
    texture2d<float, access::read> curLuma [[texture(1)]],
    device float2 *tileShifts [[buffer(0)]],
    constant TileAlignParams &p [[buffer(1)]],
    uint2 tid [[thread_position_in_grid]]
) {
    if (tid.x >= p.tileGridW || tid.y >= p.tileGridH) return;

    int hw = int(p.rawWidth >> 1);
    int hh = int(p.rawHeight >> 1);
    int tileSize = 16;
    int ox = int(tid.x) * tileSize;
    int oy = int(tid.y) * tileSize;

    float bestCost = 1e30f;
    int bestDx = 0;
    int bestDy = 0;

    for (int dy = -12; dy <= 12; dy += 2) {
        for (int dx = -12; dx <= 12; dx += 2) {
            float cost = 0.0f;
            for (int ty = 0; ty < tileSize; ty += 2) {
                int ry = clamp(oy + ty, 0, hh - 1);
                int cy = clamp(ry + dy, 0, hh - 1);
                for (int tx = 0; tx < tileSize; tx += 2) {
                    int rx = clamp(ox + tx, 0, hw - 1);
                    int cx = clamp(rx + dx, 0, hw - 1);
                    cost += abs(refLuma.read(uint2(rx, ry)).r - curLuma.read(uint2(cx, cy)).r);
                }
            }
            if (cost < bestCost) {
                bestCost = cost;
                bestDx = dx;
                bestDy = dy;
            }
        }
    }

    int fBestDx = bestDx;
    int fBestDy = bestDy;
    float fBestCost = 1e30f;
    float costGrid[3][3];

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int dx = bestDx + i;
            int dy = bestDy + j;
            float cost = 0.0f;
            for (int ty = 0; ty < tileSize; ty += 2) {
                int ry = clamp(oy + ty, 0, hh - 1);
                int cy = clamp(ry + dy, 0, hh - 1);
                for (int tx = 0; tx < tileSize; tx += 2) {
                    int rx = clamp(ox + tx, 0, hw - 1);
                    int cx = clamp(rx + dx, 0, hw - 1);
                    float d = refLuma.read(uint2(rx, ry)).r - curLuma.read(uint2(cx, cy)).r;
                    cost += d * d;
                }
            }
            costGrid[j + 1][i + 1] = cost;
            if (cost < fBestCost) {
                fBestCost = cost;
                fBestDx = dx;
                fBestDy = dy;
            }
        }
    }

    float subX = 0.0f;
    float subY = 0.0f;
    if (fBestDx == bestDx && fBestDy == bestDy) {
        float cL = costGrid[1][0], cC = costGrid[1][1], cR = costGrid[1][2];
        float cT = costGrid[0][1], cB = costGrid[2][1];
        float denomX = (cL - 2.0f * cC + cR);
        float denomY = (cT - 2.0f * cC + cB);
        if (abs(denomX) > 1e-6f) subX = clamp(0.5f * (cL - cR) / denomX, -0.5f, 0.5f);
        if (abs(denomY) > 1e-6f) subY = clamp(0.5f * (cT - cB) / denomY, -0.5f, 0.5f);
    }

    tileShifts[tid.y * p.tileGridW + tid.x] = float2(float(fBestDx) + subX, float(fBestDy) + subY) * 2.0f;
}

struct LinearBurstParams {
    uint width;
    uint height;
    uint tileGridW;
    uint tileGridH;
    float motionThreshold;
    float pad0;
    float pad1;
    float pad2;
};

kernel void linearRGBToHalfLuma(
    texture2d<float, access::read> linTex [[texture(0)]],
    texture2d<float, access::write> lumaTex [[texture(1)]],
    constant LinearBurstParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hw = p.width >> 1;
    uint hh = p.height >> 1;
    if (gid.x >= hw || gid.y >= hh) return;
    uint x0 = gid.x << 1;
    uint y0 = gid.y << 1;

    float3 c = 0.25f * (
        max(float3(0.0f), linTex.read(uint2(x0, y0)).rgb) +
        max(float3(0.0f), linTex.read(uint2(min(x0 + 1u, p.width - 1u), y0)).rgb) +
        max(float3(0.0f), linTex.read(uint2(x0, min(y0 + 1u, p.height - 1u))).rgb) +
        max(float3(0.0f), linTex.read(uint2(min(x0 + 1u, p.width - 1u), min(y0 + 1u, p.height - 1u))).rgb)
    );
    float l = dot(c, float3(0.22897f, 0.69174f, 0.07929f));
    lumaTex.write(float4(log2(1.0f + 16.0f * max(0.0f, l)), 0.0f, 0.0f, 1.0f), gid);
}

kernel void linearBurstAccum(
    texture2d<float, access::sample> curLinTex [[texture(0)]],
    texture2d<float, access::read> refLuma [[texture(1)]],
    texture2d<float, access::read> curLuma [[texture(2)]],
    texture2d<float, access::read_write> accumRGB [[texture(3)]],
    device const float2 *tileShifts [[buffer(0)]],
    constant LinearBurstParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);

    float2 refPos = float2(gid);
    float2 shift = float2(0.0f);
    if (p.motionThreshold > 0.0f) {
        float2 tileCoord = (refPos * 0.5f) / 16.0f - 0.5f;
        int tx0 = clamp(int(floor(tileCoord.x)), 0, int(p.tileGridW) - 1);
        int ty0 = clamp(int(floor(tileCoord.y)), 0, int(p.tileGridH) - 1);
        int tx1 = min(tx0 + 1, int(p.tileGridW) - 1);
        int ty1 = min(ty0 + 1, int(p.tileGridH) - 1);
        float fx = saturate(tileCoord.x - float(tx0));
        float fy = saturate(tileCoord.y - float(ty0));
        float2 s00 = tileShifts[ty0 * p.tileGridW + tx0];
        float2 s10 = tileShifts[ty0 * p.tileGridW + tx1];
        float2 s01 = tileShifts[ty1 * p.tileGridW + tx0];
        float2 s11 = tileShifts[ty1 * p.tileGridW + tx1];
        shift = mix(mix(s00, s10, fx), mix(s01, s11, fx), fy);
    }

    float2 curPos = refPos + shift;
    float2 curUV = (curPos + 0.5f) / float2(p.width, p.height);
    if (curUV.x < 0.0f || curUV.x > 1.0f || curUV.y < 0.0f || curUV.y > 1.0f) return;

    float w = 1.0f;
    if (p.motionThreshold > 0.0f) {
        int hw = int(p.width >> 1);
        int hh = int(p.height >> 1);
        int rlx = clamp(int(refPos.x * 0.5f), 0, max(0, hw - 1));
        int rly = clamp(int(refPos.y * 0.5f), 0, max(0, hh - 1));
        int clx = clamp(int(curPos.x * 0.5f), 0, max(0, hw - 1));
        int cly = clamp(int(curPos.y * 0.5f), 0, max(0, hh - 1));
        float diff = abs(refLuma.read(uint2(rlx, rly)).r - curLuma.read(uint2(clx, cly)).r);
        float u = diff / max(0.05f, p.motionThreshold);
        w = (u < 1.0f) ? pow(1.0f - u * u, 2.0f) : 0.0f;
        if (w < 1e-3f) return;
    }

    float3 rgb = max(float3(0.0f), curLinTex.sample(s, curUV).rgb);
    float4 prev = accumRGB.read(gid);
    accumRGB.write(float4(prev.rgb + rgb * w, prev.a + w), gid);
}

struct LinearFilmDevelopParams {
    uint width;
    uint height;
    uint filmStock;
    float exposureMultiplier;
    float highlightShoulder;
    float shadowToe;
    float opticalDeconv;
    float halationAmount;
    float grainAmount;
    float hdrHeadroom;
    float pad0;
    float pad1;
};

kernel void linearOpticalFilmDevelop(
    texture2d<float, access::read> accumRGB [[texture(0)]],
    texture2d<float, access::write> outHDR [[texture(1)]],
    constant LinearFilmDevelopParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;

    auto readMerged = [&](int2 coord) -> float3 {
        uint2 c = uint2(clamp(coord.x, 0, int(p.width) - 1), clamp(coord.y, 0, int(p.height) - 1));
        float4 v = accumRGB.read(c);
        return max(float3(0.0f), v.rgb / max(1e-4f, v.a));
    };

    float3 linP3 = readMerged(int2(gid));

    if (p.opticalDeconv > 0.001f) {
        float3 blur = 0.25f * (
            readMerged(int2(gid) + int2(-1, 0)) +
            readMerged(int2(gid) + int2( 1, 0)) +
            readMerged(int2(gid) + int2( 0,-1)) +
            readMerged(int2(gid) + int2( 0, 1))
        );
        float3 detail = linP3 - blur;
        float3 maxBoost = max(float3(0.004f), linP3 * 0.30f);
        linP3 = max(float3(0.0f), linP3 + clamp(detail * (p.opticalDeconv * 1.15f), -maxBoost, maxBoost));
    }

    linP3 *= p.exposureMultiplier;
    linP3 = applySharedFilmColor(linP3, p.filmStock);

    float effHalation = (p.filmStock == 2u) ? max(p.halationAmount, 0.65f) : p.halationAmount;
    if (effHalation > 0.001f && p.filmStock != 3u) {
        float3 bloom = float3(0.0f);
        const int offsets[8][2] = {{-5,0},{5,0},{0,-5},{0,5},{-4,-4},{4,-4},{-4,4},{4,4}};
        for (int i = 0; i < 8; ++i) {
            float3 nP3 = readMerged(int2(gid) + int2(offsets[i][0], offsets[i][1])) * p.exposureMultiplier;
            float nl = dot(nP3, float3(0.22897f, 0.69174f, 0.07929f));
            bloom += max(float3(0.0f), nP3 - 0.85f) * smoothstep(0.85f, 2.5f, nl);
        }
        linP3 += (bloom * 0.125f) * float3(1.0f, 0.28f, 0.06f) * effHalation * 0.42f;
    }

    float luma = max(1e-6f, dot(linP3, float3(0.22897f, 0.69174f, 0.07929f)));
    float toeL = luma * (1.0f - p.shadowToe * 0.22f * exp(-luma * 9.0f));
    float peak = max(1.0f, p.hdrHeadroom);
    float shoulder = mix(0.22f, 0.88f, p.highlightShoulder);
    float mappedL = toeL / (1.0f + shoulder * max(0.0f, toeL - 0.62f) / peak);
    mappedL = min(mappedL, peak);

    float3 outColor = linP3 * (mappedL / luma);
    float satRoll = smoothstep(peak * 0.62f, peak, mappedL) * 0.35f;
    outColor = mix(outColor, float3(mappedL), satRoll);

    float effGrain = (p.filmStock == 3u) ? max(p.grainAmount, 0.35f) : p.grainAmount;
    if (effGrain > 0.001f) {
        float n = (hash12(float2(gid)) + hash12(float2(gid) + 17.3f) - 1.0f);
        float sigma = sqrt(clamp(mappedL, 0.004f, 1.5f)) * (1.0f - smoothstep(0.85f, peak, mappedL));
        outColor = max(float3(0.0f), outColor + float3(n * sigma * effGrain * 0.045f));
    }

    outHDR.write(float4(outColor, 1.0f), gid);
}

// ============================================================================
// MARK: - 3. 82mm Dual-Wing Stereo Rectification & Preview Compositor
// ============================================================================

struct StereoRectifyParams {
    uint outWidth;
    uint outHeight;
    float rightScale;
    float rightOffsetX;
    float rightOffsetY;
    float rightRotationRad;
    uint mirrorRightX;
    uint rotateRight180;
    uint previewMode;
    float dualEVRatio;
    float hingeDivergenceRad;
    float pad0;
};

inline float2 transformRightUV(float2 uv, constant StereoRectifyParams &p, float aspectRight) {
    float aspectOut = float(p.outWidth) / max(1.0f, float(p.outHeight));
    float2 c = uv - 0.5f;
    if (p.mirrorRightX != 0u) c.x = -c.x;
    if (p.rotateRight180 != 0u) c = -c;

    // Isotropic aspect-ratio compensation keeps square/portrait Outer UW aligned with 16:9 Back Wide
    float2 phys = float2(c.x * aspectOut, c.y);
    float cs = cos(p.rightRotationRad);
    float sn = sin(p.rightRotationRad);
    float2 rPhys = float2(phys.x * cs - phys.y * sn, phys.x * sn + phys.y * cs);
    float fitK = max(aspectOut / max(0.25f, aspectRight), 1.0f);
    rPhys /= (max(0.5f, p.rightScale) * fitK);
    float2 r = float2(rPhys.x / max(0.25f, aspectRight), rPhys.y);
    r += float2(p.rightOffsetX, p.rightOffsetY);
    return r + 0.5f;
}

kernel void stereoRectifyPair(
    texture2d<float, access::sample> leftY [[texture(0)]],
    texture2d<float, access::sample> leftCbCr [[texture(1)]],
    texture2d<float, access::sample> rightY [[texture(2)]],
    texture2d<float, access::sample> rightCbCr [[texture(3)]],
    texture2d<float, access::write> outLeft [[texture(4)]],
    texture2d<float, access::write> outRight [[texture(5)]],
    constant StereoRectifyParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.outWidth || gid.y >= p.outHeight) return;
    constexpr sampler linSampler(address::clamp_to_edge, filter::linear);

    float2 uv = (float2(gid) + 0.5f) / float2(p.outWidth, p.outHeight);
    float aspectRight = float(rightY.get_width()) / max(1.0f, float(rightY.get_height()));
    float3 rgbL = sampleYUV(leftY, leftCbCr, linSampler, uv);
    float2 uvR = transformRightUV(uv, p, aspectRight);
    float3 rgbR = (uvR.x >= 0.0f && uvR.x <= 1.0f && uvR.y >= 0.0f && uvR.y <= 1.0f)
        ? sampleYUV(rightY, rightCbCr, linSampler, uvR)
        : float3(0.0f);

    outLeft.write(float4(rgbL, 1.0f), gid);
    outRight.write(float4(rgbR, 1.0f), gid);
}

kernel void stereoRectifyBGRA(
    texture2d<float, access::sample> leftIn [[texture(0)]],
    texture2d<float, access::sample> rightIn [[texture(1)]],
    texture2d<float, access::write> outLeft [[texture(2)]],
    texture2d<float, access::write> outRight [[texture(3)]],
    constant StereoRectifyParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.outWidth || gid.y >= p.outHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(p.outWidth, p.outHeight);
    float aspectRight = float(rightIn.get_width()) / max(1.0f, float(rightIn.get_height()));
    float3 rgbL = leftIn.sample(s, uv).rgb;
    float2 uvR = transformRightUV(uv, p, aspectRight);
    float3 rgbR = (uvR.x >= 0.0f && uvR.x <= 1.0f && uvR.y >= 0.0f && uvR.y <= 1.0f)
        ? rightIn.sample(s, uvR).rgb
        : float3(0.0f);
    outLeft.write(float4(rgbL, 1.0f), gid);
    outRight.write(float4(rgbR, 1.0f), gid);
}

kernel void stereoCompositePreview(
    texture2d<float, access::sample> leftTex [[texture(0)]],
    texture2d<float, access::sample> rightTex [[texture(1)]],
    texture2d<float, access::sample> disparityTex [[texture(2)]],
    texture2d<float, access::write> outPreview [[texture(3)]],
    constant StereoRectifyParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.outWidth || gid.y >= p.outHeight) return;
    constexpr sampler linSampler(address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(p.outWidth, p.outHeight);

    float3 L = leftTex.sample(linSampler, uv).rgb;
    float3 R = rightTex.sample(linSampler, uv).rgb;
    float3 outRGB = L;

    if (p.previewMode == 0u) {
        outRGB = float3(L.r, R.g, R.b);
    } else if (p.previewMode == 1u) {
        if (uv.x < 0.5f) {
            outRGB = leftTex.sample(linSampler, float2(uv.x * 2.0f, uv.y)).rgb;
        } else {
            outRGB = rightTex.sample(linSampler, float2((uv.x - 0.5f) * 2.0f, uv.y)).rgb;
        }
    } else if (p.previewMode == 2u) {
        float2 dInfo = disparityTex.sample(linSampler, uv).rg;
        float normDisp = saturate((dInfo.r + 40.0f) / 88.0f);
        outRGB = mix(L * 0.22f, turboColormap(normDisp), mix(0.45f, 0.88f, dInfo.g));
    } else if (p.previewMode == 4u) {
        // Disparity-aligned single-instant Dual-Sensor HDR
        float2 dInfo = disparityTex.sample(linSampler, uv).rg;
        float2 warpedUV = clamp(uv + float2(dInfo.r / float(p.outWidth), 0.0f), float2(0.0f), float2(1.0f));
        float3 Raligned = rightTex.sample(linSampler, warpedUV).rgb;
        float3 linL = pow(max(L, 0.0f), 2.2f);
        float3 linR = pow(max(Raligned, 0.0f), 2.2f) * max(1.0f, p.dualEVRatio);
        float lumaL = dot(linL, float3(0.2126f, 0.7152f, 0.0722f));
        float hiBlend = smoothstep(0.62f, 0.94f, lumaL) * mix(0.55f, 1.0f, dInfo.g);
        float3 fused = mix(linL, linR, hiBlend);
        float fl = max(1e-5f, dot(fused, float3(0.2126f, 0.7152f, 0.0722f)));
        float tm = fl / (1.0f + 0.35f * fl);
        outRGB = pow(saturate(fused * (tm / fl)), 1.0f / 2.2f);
    }

    outPreview.write(float4(outRGB, 1.0f), gid);
}

// ============================================================================
// MARK: - 4. Illumination-Invariant Census + SGM Stereo & Guided Upsampling
// ============================================================================

struct SGMCensusParams {
    uint width;
    uint height;
    uint pad0;
    uint pad1;
};

kernel void stereoCensusEncode(
    texture2d<float, access::sample> rgbTex [[texture(0)]],
    texture2d<uint, access::write> outCensus [[texture(1)]],
    texture2d<float, access::write> outLumaGrad [[texture(2)]],
    constant SGMCensusParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 inv = 1.0f / float2(p.width, p.height);
    float2 uv = (float2(gid) + 0.5f) * inv;

    auto lumAt = [&](float2 o) -> float {
        float3 c = rgbTex.sample(s, uv + o * inv).rgb;
        return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    };

    float center = lumAt(float2(0.0f));
    float gx = 0.5f * (lumAt(float2(1.0f, 0.0f)) - lumAt(float2(-1.0f, 0.0f)));
    float gy = 0.5f * (lumAt(float2(0.0f, 1.0f)) - lumAt(float2(0.0f, -1.0f)));
    float gMag = sqrt(gx * gx + gy * gy);
    outLumaGrad.write(float4(center, gx, gy, gMag), gid);

    uint lo = 0u;
    uint hi = 0u;
    uint bitIdx = 0u;
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float n = lumAt(float2(float(dx), float(dy)));
            uint b = (n > center + 0.002f) ? 1u : 0u;
            if (bitIdx < 32u) {
                lo |= (b << bitIdx);
            } else {
                hi |= (b << (bitIdx - 32u));
            }
            bitIdx++;
        }
    }
    outCensus.write(uint4(lo, hi, 0u, 0u), gid);
}

struct SGMCostParams {
    uint width;
    uint height;
    uint numDisp;
    int minDisp;
    float epiDirX;
    float epiDirY;
    float gradWeight;
    float pad0;
};

kernel void stereoSGMCostVolume(
    texture2d<uint, access::read> leftCensus [[texture(0)]],
    texture2d<uint, access::read> rightCensus [[texture(1)]],
    texture2d<float, access::read> leftGrad [[texture(2)]],
    texture2d<float, access::read> rightGrad [[texture(3)]],
    device uchar *costVol [[buffer(0)]],
    device ushort *aggVol [[buffer(1)]],
    constant SGMCostParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;

    uint2 cL = leftCensus.read(gid).xy;
    float4 gL = leftGrad.read(gid);
    uint baseIdx = (gid.y * p.width + gid.x) * p.numDisp;

    for (uint di = 0u; di < p.numDisp; ++di) {
        float d = float(p.minDisp + int(di));
        int rx = int(round(float(gid.x) - p.epiDirX * d));
        int ry = int(round(float(gid.y) - p.epiDirY * d));
        uchar costVal;
        if (rx < 0 || rx >= int(p.width) || ry < 0 || ry >= int(p.height)) {
            costVal = 190u;
        } else {
            uint2 rCoord = uint2(uint(rx), uint(ry));
            uint2 cR = rightCensus.read(rCoord).xy;
            float4 gR = rightGrad.read(rCoord);
            uint ham = popcount(cL.x ^ cR.x) + popcount(cL.y ^ cR.y);
            float gDiff = abs(gL.y - gR.y) + abs(gL.z - gR.z);
            float combined = float(ham) * 3.1f + min(55.0f, gDiff * p.gradWeight);
            costVal = uchar(clamp(combined, 0.0f, 255.0f));
        }
        costVol[baseIdx + di] = costVal;
        aggVol[baseIdx + di] = 0u;
    }
}

struct SGMPathParams {
    uint width;
    uint height;
    uint numDisp;
    uint pathDir;
    float p1;
    float p2Base;
    float edgeBeta;
    float pad0;
};

kernel void stereoSGMPathAggregate(
    device const uchar *costVol [[buffer(0)]],
    device ushort *aggVol [[buffer(1)]],
    texture2d<float, access::read> leftGrad [[texture(0)]],
    constant SGMPathParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint D = min(p.numDisp, 64u);
    bool horiz = (p.pathDir == 0u || p.pathDir == 1u);
    uint lineCount = horiz ? p.height : p.width;
    if (tid >= lineCount) return;

    uint steps = horiz ? p.width : p.height;
    bool forward = (p.pathDir == 0u || p.pathDir == 2u);

    float prevL[64];
    float curL[64];
    float prevMin = 0.0f;

    for (uint s = 0u; s < steps; ++s) {
        uint idxAlong = forward ? s : (steps - 1u - s);
        uint x = horiz ? idxAlong : tid;
        uint y = horiz ? tid : idxAlong;
        uint baseIdx = (y * p.width + x) * D;

        if (s == 0u) {
            float m = 1e9f;
            for (uint d = 0u; d < D; ++d) {
                float c = float(costVol[baseIdx + d]);
                prevL[d] = c;
                aggVol[baseIdx + d] += ushort(min(c, 16000.0f));
                m = min(m, c);
            }
            prevMin = m;
            continue;
        }

        float edgeGrad = leftGrad.read(uint2(x, y)).a;
        float p2 = max(p.p1 + 6.0f, p.p2Base / (1.0f + p.edgeBeta * edgeGrad));
        float newMin = 1e9f;

        for (uint d = 0u; d < D; ++d) {
            float rawC = float(costVol[baseIdx + d]);
            float cSame = prevL[d];
            float cM1 = (d > 0u) ? (prevL[d - 1u] + p.p1) : 1e9f;
            float cP1 = (d + 1u < D) ? (prevL[d + 1u] + p.p1) : 1e9f;
            float cJump = prevMin + p2;
            float bestPrev = min(min(cSame, cJump), min(cM1, cP1));
            float val = rawC + bestPrev - prevMin;
            curL[d] = val;
            newMin = min(newMin, val);
            aggVol[baseIdx + d] += ushort(clamp(val, 0.0f, 16000.0f));
        }
        for (uint d = 0u; d < D; ++d) {
            prevL[d] = curL[d];
        }
        prevMin = newMin;
    }
}

struct SGMResolveParams {
    uint width;
    uint height;
    uint numDisp;
    int minDisp;
    float epiDirX;
    float epiDirY;
    uint passMode;
    float dispOutputScale;
};

kernel void stereoSGMResolveAndLRFill(
    device const ushort *aggVol [[buffer(0)]],
    texture2d<float, access::read> rawDispIn [[texture(0)]],
    texture2d<float, access::read> leftGrad [[texture(1)]],
    texture2d<float, access::write> outDisp [[texture(2)]],
    constant SGMResolveParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint D = min(p.numDisp, 64u);

    if (p.passMode == 0u) {
        uint baseIdx = (gid.y * p.width + gid.x) * D;
        uint bestD = 0u;
        float bestC = 1e9f;
        float secondC = 1e9f;

        for (uint d = 0u; d < D; ++d) {
            float c = float(aggVol[baseIdx + d]);
            if (c < bestC) {
                secondC = bestC;
                bestC = c;
                bestD = d;
            } else if (c < secondC) {
                secondC = c;
            }
        }

        float subD = float(bestD);
        if (bestD > 0u && bestD + 1u < D) {
            float cPrev = float(aggVol[baseIdx + bestD - 1u]);
            float cNext = float(aggVol[baseIdx + bestD + 1u]);
            float denom = max(1.0f, cPrev - 2.0f * bestC + cNext);
            subD += clamp(0.5f * (cPrev - cNext) / denom, -0.5f, 0.5f);
        }

        float dispPx = float(p.minDisp) + subD;
        float uniq = saturate((secondC - bestC) / max(12.0f, bestC * 0.14f));

        int rx = int(round(float(gid.x) - p.epiDirX * dispPx));
        int ry = int(round(float(gid.y) - p.epiDirY * dispPx));
        float lrConf = 1.0f;
        if (rx < 1 || rx >= int(p.width) - 1 || ry < 1 || ry >= int(p.height) - 1) {
            lrConf = 0.15f;
        } else {
            float minAltC = bestC;
            for (int dd = -16; dd <= 16; dd += 2) {
                int testD = int(bestD) + dd;
                if (testD < 0 || testD >= int(D)) continue;
                int lx = rx + int(round(p.epiDirX * float(p.minDisp + testD)));
                int ly = ry + int(round(p.epiDirY * float(p.minDisp + testD)));
                if (lx < 0 || lx >= int(p.width) || ly < 0 || ly >= int(p.height)) continue;
                float altC = float(aggVol[(uint(ly) * p.width + uint(lx)) * D + uint(testD)]);
                if (altC < minAltC * 0.90f && abs(dd) > 2) {
                    lrConf = 0.08f;
                    break;
                }
            }
        }
        outDisp.write(float4(dispPx, uniq * lrConf, 0.0f, 1.0f), gid);
        return;
    }

    float2 cur = rawDispIn.read(gid).rg;
    float dVal = cur.x;
    float conf = cur.y;

    if (conf < 0.22f) {
        float leftD = dVal, rightD = dVal;
        bool foundL = false, foundR = false;
        for (int s = 1; s <= 28; ++s) {
            if (!foundL) {
                int sx = clamp(int(round(float(gid.x) - p.epiDirX * float(s))), 0, int(p.width) - 1);
                int sy = clamp(int(round(float(gid.y) - p.epiDirY * float(s))), 0, int(p.height) - 1);
                float2 n = rawDispIn.read(uint2(uint(sx), uint(sy))).rg;
                if (n.y >= 0.25f) { leftD = n.x; foundL = true; }
            }
            if (!foundR) {
                int sx = clamp(int(round(float(gid.x) + p.epiDirX * float(s))), 0, int(p.width) - 1);
                int sy = clamp(int(round(float(gid.y) + p.epiDirY * float(s))), 0, int(p.height) - 1);
                float2 n = rawDispIn.read(uint2(uint(sx), uint(sy))).rg;
                if (n.y >= 0.25f) { rightD = n.x; foundR = true; }
            }
            if (foundL && foundR) break;
        }
        if (foundL && foundR) dVal = min(leftD, rightD);
        else if (foundL) dVal = leftD;
        else if (foundR) dVal = rightD;
    }

    float centerL = leftGrad.read(gid).r;
    float wSum = 0.0f;
    float dSum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int sy = clamp(int(gid.y) + dy, 0, int(p.height) - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int sx = clamp(int(gid.x) + dx, 0, int(p.width) - 1);
            float2 nd = rawDispIn.read(uint2(uint(sx), uint(sy))).rg;
            float nL = leftGrad.read(uint2(uint(sx), uint(sy))).r;
            float dl = nL - centerL;
            float dd = nd.x - dVal;
            float w = exp(-(float(dx * dx + dy * dy) * 0.18f + dl * dl * 110.0f + dd * dd * 0.04f)) * max(0.15f, nd.y);
            dSum += nd.x * w;
            wSum += w;
        }
    }
    float polished = (wSum > 1e-4f) ? (dSum / wSum) : dVal;
    float outScale = (p.dispOutputScale > 0.01f) ? p.dispOutputScale : 1.0f;
    outDisp.write(float4(polished * outScale, max(conf, 0.45f), 0.0f, 1.0f), gid);
}

struct GuidedUpsampleParams {
    uint outWidth;
    uint outHeight;
    float dispScaleFactor;
    float guideEps;
};

kernel void guidedDisparityUpsample(
    texture2d<float, access::sample> fullRGB [[texture(0)]],
    texture2d<float, access::sample> lowDisp [[texture(1)]],
    texture2d<float, access::write> outFullDisp [[texture(2)]],
    constant GuidedUpsampleParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.outWidth || gid.y >= p.outHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 inv = 1.0f / float2(p.outWidth, p.outHeight);
    float2 uv = (float2(gid) + 0.5f) * inv;

    float meanI = 0.0f, meanD = 0.0f, meanII = 0.0f, meanID = 0.0f;
    float minD = 1e9f, maxD = -1e9f;
    float wSum = 0.0f;
    const float stridePx = max(1.5f, p.dispScaleFactor * 0.95f);

    float3 cCenter = fullRGB.sample(s, uv).rgb;
    float lCenter = dot(cCenter, float3(0.2126f, 0.7152f, 0.0722f));

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float2 suv = uv + float2(float(dx), float(dy)) * stridePx * inv;
            float3 c = fullRGB.sample(s, suv).rgb;
            float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
            float2 ds = lowDisp.sample(s, suv).rg;
            float d = ds.x * p.dispScaleFactor;
            float w = max(0.2f, ds.y) * exp(-0.12f * float(dx * dx + dy * dy));
            meanI += l * w;
            meanD += d * w;
            meanII += l * l * w;
            meanID += l * d * w;
            wSum += w;
            minD = min(minD, d);
            maxD = max(maxD, d);
        }
    }

    meanI /= wSum;
    meanD /= wSum;
    meanII /= wSum;
    meanID /= wSum;

    float varI = max(0.0f, meanII - meanI * meanI);
    float covID = meanID - meanI * meanD;
    float a = covID / (varI + p.guideEps);
    float b = meanD - a * meanI;
    float dOut = clamp(a * lCenter + b, minD, maxD);

    outFullDisp.write(float4(dOut, 1.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// MARK: - 5. Live Viewfinder Film/Depth Preview, Light Delta & 2-Eye 3D Parallax
// ============================================================================

struct LightDeltaParams {
    uint width;
    uint height;
    float gain;
    float pad0;
};

kernel void computeLinearLightDelta(
    texture2d<float, access::sample> flashTex [[texture(0)]],
    texture2d<float, access::sample> ambientTex [[texture(1)]],
    texture2d<float, access::write> outDelta [[texture(2)]],
    constant LightDeltaParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 inv = 1.0f / float2(p.width, p.height);
    float2 uv = (float2(gid) + 0.5f) * inv;

    float3 linF = pow(max(flashTex.sample(s, uv).rgb, 0.0f), 2.2f);
    float3 linA = pow(max(ambientTex.sample(s, uv).rgb, 0.0f), 2.2f);
    float3 delta = max(float3(0.0f), linF - linA) * p.gain;

    float3 negErr = max(float3(0.0f), linA - linF);
    float motionGate = 1.0f - smoothstep(0.06f, 0.22f, length(negErr));
    outDelta.write(float4(delta * motionGate, 1.0f), gid);
}

struct LightFieldRenderParams {
    uint width;
    uint height;
    float focusDisparityPx;
    float apertureBlurScale;
    uint lensProfile;
    uint filmStock;
    float exposureEV;
    float grainAmount;
    float hdrHeadroom;
    float studioKeyStrength;
    float studioFalloff;
    float wipeX;
    float4 studioKeyTintAndFlags;
};

/// Live viewfinder Film Stock preview and Depth Map peek (always runs zero-blur in live viewfinder).
kernel void lightFieldMasterRender(
    texture2d<float, access::sample> leftTex [[texture(0)]],
    texture2d<float, access::sample> dispTex [[texture(1)]],
    texture2d<float, access::sample> lightDeltaTex [[texture(2)]],
    texture2d<float, access::write> outHDR [[texture(3)]],
    constant LightFieldRenderParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 dims = float2(p.width, p.height);
    float2 inv = 1.0f / dims;
    float2 uv = (float2(gid) + 0.5f) * inv;

    uint flags = uint(round(p.studioKeyTintAndFlags.w));
    bool showDepthMap = (flags & 4u) != 0u;
    float centerDisp = dispTex.sample(s, uv).r;

    if (showDepthMap) {
        float longDim = max(dims.x, dims.y);
        float normD = saturate((centerDisp + longDim * 0.006f) / max(24.0f, longDim * 0.068f));
        float3 turbo = turboColormap(normD);
        float bandW = max(1.5f, longDim * 0.003f);
        float focusBand = exp(-pow((centerDisp - p.focusDisparityPx) / bandW, 2.0f));
        float3 vis = mix(turbo, float3(1.0f), focusBand * 0.42f);
        outHDR.write(float4(pow(saturate(vis), 2.2f), 1.0f), gid);
        return;
    }

    float3 c = max(float3(0.0f), leftTex.sample(s, uv).rgb);
    float3 lin = select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f);
    float3 gradedHDR = applyOpticalFilmStock(lin * exp2(p.exposureEV), p.filmStock, p.hdrHeadroom, float2(gid), p.grainAmount);
    outHDR.write(float4(gradedHDR, 1.0f), gid);
}

struct LightFieldParallaxParams {
    uint width;
    uint height;
    float tiltX;
    float tiltY;
    float focusDisparityPx;
    float parallaxStrength;
    float epiDirX;
    float epiDirY;
};

kernel void lightField3DParallax(
    texture2d<float, access::sample> leftTex [[texture(0)]],
    texture2d<float, access::sample> rightTex [[texture(1)]],
    texture2d<float, access::sample> dispTex [[texture(2)]],
    texture2d<float, access::write> outBGRA [[texture(3)]],
    constant LightFieldParallaxParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 dims = float2(p.width, p.height);
    float2 inv = 1.0f / dims;
    float2 baseUV = (float2(gid) + 0.5f) * inv;
    float2 uv = (baseUV - 0.5f) * 0.94f + 0.5f;

    float2 shiftDir = float2(p.tiltX, p.tiltY * 0.65f) * p.parallaxStrength;

    float2 curUV = uv;
    float dEst = dispTex.sample(s, curUV).r;
    for (int it = 0; it < 4; ++it) {
        float relD = dEst - p.focusDisparityPx;
        float2 candUV = clamp(uv - shiftDir * relD * inv, float2(0.002f), float2(0.998f));
        float dNew = dispTex.sample(s, candUV).r;
        dEst = mix(dEst, max(dEst * 0.35f + dNew * 0.65f, dNew), 0.72f);
        curUV = candUV;
    }

    float3 colL = leftTex.sample(s, curUV).rgb;

    float rightEyeWeight = saturate(dot(shiftDir, float2(p.epiDirX, p.epiDirY)) * 0.85f);
    if (rightEyeWeight > 0.02f) {
        float2 epiUV = float2(p.epiDirX, p.epiDirY) * dEst * inv;
        float2 rightUV = clamp(curUV - epiUV, float2(0.002f), float2(0.998f));
        float3 colR = rightTex.sample(s, rightUV).rgb;
        float dNbr = dispTex.sample(s, clamp(curUV + float2(p.epiDirX, p.epiDirY) * 4.0f * inv, float2(0.0f), float2(1.0f))).r;
        float cliff = smoothstep(2.0f, 9.0f, abs(dNbr - dEst));
        float blend = saturate(rightEyeWeight * (0.25f + 0.70f * cliff));
        colL = mix(colL, colR, blend);
    }

    outBGRA.write(float4(saturate(colL), 1.0f), gid);
}

// ============================================================================
// MARK: - 6. ANE Stereo-Flow + Hair Matte Fusion & 3-Pass Zero-Halo Cinema Bokeh
// ============================================================================

struct FuseFlowMatteParams {
    uint outWidth;
    uint outHeight;
    float epiDirX;
    float epiDirY;
    float flowToFullScale;
    float fgMedianDisp;
    float bgMedianDisp;
    uint hasForegroundMatte;
};

kernel void fuseOpticalFlowAndMatte(
    texture2d<float, access::sample> fullRGB [[texture(0)]],
    texture2d<float, access::sample> flowTex [[texture(1)]],
    texture2d<float, access::sample> matteTex [[texture(2)]],
    texture2d<float, access::write> outDepthMatte [[texture(3)]],
    constant FuseFlowMatteParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.outWidth || gid.y >= p.outHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 inv = 1.0f / float2(p.outWidth, p.outHeight);
    float2 uv = (float2(gid) + 0.5f) * inv;

    float3 cCenter = fullRGB.sample(s, uv).rgb;
    float lCenter = dot(cCenter, float3(0.2126f, 0.7152f, 0.0722f));
    float matte = (p.hasForegroundMatte != 0u) ? saturate(matteTex.sample(s, uv).r) : 0.0f;

    float dSum = 0.0f;
    float wSum = 0.0f;
    float stridePx = max(2.0f, p.flowToFullScale * 1.4f);
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float2 suv = uv + float2(float(dx), float(dy)) * stridePx * inv;
            float2 fv = flowTex.sample(s, suv).rg;
            float proj = (fv.x * p.epiDirX + fv.y * p.epiDirY) * p.flowToFullScale;
            float3 nc = fullRGB.sample(s, suv).rgb;
            float nl = dot(nc, float3(0.2126f, 0.7152f, 0.0722f));
            float nm = (p.hasForegroundMatte != 0u) ? saturate(matteTex.sample(s, suv).r) : 0.0f;
            float dl = nl - lCenter;
            float dm = nm - matte;
            float w = exp(-(float(dx * dx + dy * dy) * 0.22f + dl * dl * 45.0f + dm * dm * 18.0f));
            dSum += proj * w;
            wSum += w;
        }
    }
    float metricDisp = (wSum > 1e-4f) ? (dSum / wSum) : 0.0f;

    if (p.hasForegroundMatte != 0u) {
        float sep = max(6.0f * (float(p.outWidth) / 1280.0f), p.fgMedianDisp - p.bgMedianDisp);
        float fgFloor = p.bgMedianDisp + sep * 0.72f;
        float fgRefined = mix(max(fgFloor, p.fgMedianDisp), metricDisp, 0.35f);
        float bgRefined = min(metricDisp, p.fgMedianDisp - sep * 0.22f);
        metricDisp = mix(bgRefined, fgRefined, smoothstep(0.12f, 0.88f, matte));
    }

    outDepthMatte.write(float4(metricDisp, matte, 0.0f, 1.0f), gid);
}

struct CinemaBokehParams {
    uint fullWidth;
    uint fullHeight;
    uint halfWidth;
    uint halfHeight;
    float focusDisparityPx;
    float apertureBlurScale;
    uint lensProfile;
    uint filmStock;
    float exposureEV;
    float grainAmount;
    float hdrHeadroom;
    float studioFalloff;
    float wipeX;
    float leftKeyPower;
    float rightKeyPower;
    float flagsBits;
    float4 leftKeyTint;
    float4 rightKeyTint;
};

inline float3 evaluateLinearStudioColor(
    texture2d<float, access::sample> fullRGB,
    texture2d<float, access::sample> deltaLeft,
    texture2d<float, access::sample> deltaRight,
    sampler s,
    float2 uv,
    constant CinemaBokehParams &p,
    bool expandSpecHDR
) {
    float3 baseSrgb = max(float3(0.0f), fullRGB.sample(s, uv).rgb);
    float3 lin = pow(baseSrgb, 2.2f);
    uint flags = uint(round(p.flagsBits));
    if ((flags & 1u) != 0u) {
        float3 dL = max(float3(0.0f), deltaLeft.sample(s, uv).rgb);
        float3 dR = max(float3(0.0f), deltaRight.sample(s, uv).rgb);
        lin += dL * p.leftKeyTint.rgb * p.leftKeyPower + dR * p.rightKeyTint.rgb * p.rightKeyPower;
    }
    if (expandSpecHDR) {
        float lm = dot(lin, float3(0.22897f, 0.69174f, 0.07929f));
        if (lm > 0.68f) {
            float extra = pow((lm - 0.68f) / 0.32f, 2.1f) * max(0.0f, p.hdrHeadroom - 1.0f) * 1.45f;
            lin *= (1.0f + extra / max(0.01f, lm));
        }
    }
    return lin;
}

kernel void bokehBuildInpaintedLayers(
    texture2d<float, access::sample> fullRGB [[texture(0)]],
    texture2d<float, access::sample> depthMatte [[texture(1)]],
    texture2d<float, access::sample> deltaLeft [[texture(2)]],
    texture2d<float, access::sample> deltaRight [[texture(3)]],
    texture2d<float, access::write> outBgLayer [[texture(4)]],
    texture2d<float, access::write> outFgLayer [[texture(5)]],
    constant CinemaBokehParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.halfWidth || gid.y >= p.halfHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 invH = 1.0f / float2(p.halfWidth, p.halfHeight);
    float2 uv = (float2(gid) + 0.5f) * invH;

    float resScale = float(p.halfWidth) / 640.0f;
    float maxHalfRad = 28.0f * resScale;

    float2 dm = depthMatte.sample(s, uv).rg;
    float disp = dm.x;
    float matte = dm.y;
    float signedCoC = (disp - p.focusDisparityPx) * p.apertureBlurScale * 0.62f;
    float bgCoC = clamp(max(0.0f, -signedCoC), 0.0f, maxHalfRad);
    float fgCoC = clamp(max(0.0f, signedCoC), 0.0f, maxHalfRad);

    float3 lin = evaluateLinearStudioColor(fullRGB, deltaLeft, deltaRight, s, uv, p, true);

    float nearAlpha = smoothstep(1.2f * resScale, 4.5f * resScale, fgCoC);
    outFgLayer.write(float4(lin * nearAlpha, nearAlpha), gid);

    bool isCloserThanBG = (signedCoC > -1.0f * resScale) && (matte > 0.35f || signedCoC > 1.5f * resScale);
    if (!isCloserThanBG) {
        outBgLayer.write(float4(lin, bgCoC), gid);
        return;
    }

    float3 inpaintRGB = float3(0.0f);
    float inpaintCoC = 0.0f;
    float wTot = 0.0f;
    const float dirs[12][2] = {
        {1,0},{-1,0},{0,1},{0,-1},
        {0.866f,0.5f},{-0.866f,0.5f},{0.866f,-0.5f},{-0.866f,-0.5f},
        {0.5f,0.866f},{-0.5f,0.866f},{0.5f,-0.866f},{-0.5f,-0.866f}
    };
    for (int d = 0; d < 12; ++d) {
        float2 dir = float2(dirs[d][0], dirs[d][1]);
        for (int step = 1; step <= 4; ++step) {
            float dist = float(step) * 7.5f * resScale;
            float2 suv = clamp(uv + dir * dist * invH, float2(0.002f), float2(0.998f));
            float2 sdm = depthMatte.sample(s, suv).rg;
            float sSigned = (sdm.x - p.focusDisparityPx) * p.apertureBlurScale * 0.62f;
            if (sdm.y < 0.25f && sSigned < -0.5f * resScale) {
                float3 bgCol = evaluateLinearStudioColor(fullRGB, deltaLeft, deltaRight, s, suv, p, true);
                float w = 1.0f / (1.0f + float(step) * 0.7f);
                inpaintRGB += bgCol * w;
                inpaintCoC += clamp(-sSigned, 0.0f, maxHalfRad) * w;
                wTot += w;
                break;
            }
        }
    }

    if (wTot > 1e-4f) {
        outBgLayer.write(float4(inpaintRGB / wTot, inpaintCoC / wTot), gid);
    } else {
        outBgLayer.write(float4(lin, bgCoC), gid);
    }
}

kernel void bokehDenseOpticalConvolve(
    texture2d<float, access::sample> bgLayer [[texture(0)]],
    texture2d<float, access::sample> fgLayer [[texture(1)]],
    texture2d<float, access::write> outBgBokeh [[texture(2)]],
    texture2d<float, access::write> outFgBokeh [[texture(3)]],
    constant CinemaBokehParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.halfWidth || gid.y >= p.halfHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 dims = float2(p.halfWidth, p.halfHeight);
    float2 inv = 1.0f / dims;
    float2 uv = (float2(gid) + 0.5f) * inv;

    float4 bgCenter = bgLayer.sample(s, uv);
    float centerRad = bgCenter.a;

    float2 fromCenter = (uv - 0.5f) * float2(dims.x / dims.y, 1.0f);
    float radialR = length(fromCenter);
    float2 radDir = (radialR > 1e-4f) ? (fromCenter / radialR) : float2(1.0f, 0.0f);
    float2 tanDir = float2(-radDir.y, radDir.x);

    const int TAPS = 96;
    const float GOLDEN = 2.39996323f;

    float3 bgOut = bgCenter.rgb;
    if (centerRad >= 0.75f && p.apertureBlurScale > 0.02f) {
        float3 acc = bgCenter.rgb * 0.6f;
        float wTot = 0.6f;
        for (int i = 0; i < TAPS; ++i) {
            float rNorm = sqrt((float(i) + 0.5f) / float(TAPS));
            float theta = float(i) * GOLDEN;
            float2 disc = float2(cos(theta), sin(theta)) * rNorm;

            float bladeW = 1.0f;
            float2 shaped = disc;
            if (p.lensProfile == 0u) {
                float catSq = 1.0f - saturate(radialR * 0.55f) * 0.42f;
                shaped = radDir * (dot(disc, radDir) * catSq) + tanDir * dot(disc, tanDir);
                bladeW = mix(0.85f, 1.42f, smoothstep(0.68f, 0.97f, rNorm));
            } else if (p.lensProfile == 1u) {
                bladeW = exp(-0.75f * rNorm * rNorm);
            } else if (p.lensProfile == 2u) {
                shaped = float2(disc.x * 0.54f, disc.y * 1.38f);
                bladeW = mix(0.92f, 1.25f, smoothstep(0.70f, 0.97f, rNorm));
            } else if (p.lensProfile == 3u) {
                float sq = 1.0f - saturate(radialR * 0.85f) * 0.64f;
                shaped = radDir * (dot(disc, radDir) * sq) + tanDir * (dot(disc, tanDir) * (1.0f + saturate(radialR * 0.65f) * 0.35f));
                bladeW = mix(0.82f, 1.50f, smoothstep(0.72f, 0.97f, rNorm));
            } else {
                float sector = 6.2831853f / 7.0f;
                float aMod = fmod(theta + 6.2831853f, sector) - sector * 0.5f;
                float polyLim = cos(sector * 0.5f) / max(0.5f, cos(aMod));
                if (rNorm > polyLim) continue;
                bladeW = 1.06f;
            }

            float2 suv = uv + shaped * centerRad * inv;
            float4 tap = bgLayer.sample(s, suv);
            float tapRad = tap.a;
            float distPx = length(shaped) * centerRad;
            float radGate = smoothstep(distPx - 2.0f, distPx + 2.5f, max(centerRad, tapRad));
            float tapL = dot(tap.rgb, float3(0.22897f, 0.69174f, 0.07929f));
            float specW = 1.0f + smoothstep(0.90f, 3.0f, tapL) * 1.85f;
            float w = bladeW * radGate * specW;
            acc += tap.rgb * w;
            wTot += w;
        }
        bgOut = acc / max(1e-4f, wTot);
    }

    if (p.lensProfile == 2u) {
        float3 streak = float3(0.0f);
        for (int k = -7; k <= 7; ++k) {
            if (k == 0) continue;
            float3 sl = bgLayer.sample(s, uv + float2(float(k) * 4.5f * inv.x, 0.0f)).rgb;
            float lm = dot(sl, float3(0.22897f, 0.69174f, 0.07929f));
            streak += max(float3(0.0f), sl - 1.15f) * smoothstep(1.15f, 3.0f, lm) * exp(-abs(float(k)) * 0.22f);
        }
        bgOut += streak * float3(0.18f, 0.62f, 1.0f) * 0.14f;
    }
    outBgBokeh.write(float4(bgOut, centerRad), gid);

    float4 fgCenter = fgLayer.sample(s, uv);
    float fgBlurRad = clamp(12.0f * (dims.x / 640.0f) * p.apertureBlurScale, 0.0f, 22.0f * (dims.x / 640.0f));
    if (fgBlurRad >= 1.0f) {
        float4 fgAcc = fgCenter;
        float fgW = 1.0f;
        const int FG_TAPS = 32;
        for (int i = 0; i < FG_TAPS; ++i) {
            float rNorm = sqrt((float(i) + 0.5f) / float(FG_TAPS));
            float theta = float(i) * GOLDEN;
            float2 suv = uv + float2(cos(theta), sin(theta)) * (rNorm * fgBlurRad) * inv;
            fgAcc += fgLayer.sample(s, suv);
            fgW += 1.0f;
        }
        outFgBokeh.write(fgAcc / fgW, gid);
    } else {
        outFgBokeh.write(fgCenter, gid);
    }
}

kernel void bokehFinalCompositeAndFilm(
    texture2d<float, access::sample> fullRGB [[texture(0)]],
    texture2d<float, access::sample> depthMatte [[texture(1)]],
    texture2d<float, access::sample> bgBokeh [[texture(2)]],
    texture2d<float, access::sample> fgBokeh [[texture(3)]],
    texture2d<float, access::sample> deltaLeft [[texture(4)]],
    texture2d<float, access::sample> deltaRight [[texture(5)]],
    texture2d<float, access::write> outHDR [[texture(6)]],
    constant CinemaBokehParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.fullWidth || gid.y >= p.fullHeight) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float2 dims = float2(p.fullWidth, p.fullHeight);
    float2 inv = 1.0f / dims;
    float2 uv = (float2(gid) + 0.5f) * inv;

    uint flags = uint(round(p.flagsBits));
    bool has2ZoneLight = (flags & 1u) != 0u;
    bool showDepthMap = (flags & 2u) != 0u;
    bool showLightMap = (flags & 4u) != 0u;
    float2 dm = depthMatte.sample(s, uv).rg;
    float disp = dm.x;
    float matte = dm.y;

    if (showDepthMap) {
        float longDim = max(dims.x, dims.y);
        float normD = saturate((disp + longDim * 0.008f) / max(24.0f, longDim * 0.075f));
        float3 turbo = turboColormap(normD);
        float bandW = max(2.0f, longDim * 0.003f);
        float focusBand = exp(-pow((disp - p.focusDisparityPx) / bandW, 2.0f));
        float3 vis = mix(turbo, float3(1.0f), focusBand * 0.45f);
        outHDR.write(float4(pow(saturate(vis), 2.2f), 1.0f), gid);
        return;
    }

    if (showLightMap) {
        float3 amb = pow(max(fullRGB.sample(s, uv).rgb, 0.0f), 2.2f);
        if (has2ZoneLight) {
            float3 dL = max(float3(0.0f), deltaLeft.sample(s, uv).rgb) * p.leftKeyTint.rgb * max(0.5f, p.leftKeyPower);
            float3 dR = max(float3(0.0f), deltaRight.sample(s, uv).rgb) * p.rightKeyTint.rgb * max(0.5f, p.rightKeyPower);
            float3 proof = amb * 0.08f + (dL + dR) * 2.2f;
            outHDR.write(float4(min(proof, float3(p.hdrHeadroom)), 1.0f), gid);
        } else {
            outHDR.write(float4(amb * 0.15f, 1.0f), gid);
        }
        return;
    }

    float expMul = exp2(p.exposureEV);

    if (p.wipeX > 0.01f && p.wipeX < 0.99f) {
        if (abs(uv.x - p.wipeX) < 0.0022f) {
            outHDR.write(float4(1.0f, 0.85f, 0.15f, 1.0f), gid);
            return;
        }
        if (uv.x < p.wipeX) {
            float3 rawFlat = pow(max(fullRGB.sample(s, uv).rgb, 0.0f), 2.2f);
            outHDR.write(float4(rawFlat * expMul, 1.0f), gid);
            return;
        }
    }

    float3 sharpLin = evaluateLinearStudioColor(fullRGB, deltaLeft, deltaRight, s, uv, p, true);
    float4 bgB = bgBokeh.sample(s, uv);
    float4 fgB = fgBokeh.sample(s, uv);

    float resScale = dims.x / 1280.0f;
    float signedCoC = (disp - p.focusDisparityPx) * p.apertureBlurScale * 1.15f;
    float bgBlurAmt = smoothstep(0.6f * resScale, 4.2f * resScale, -signedCoC);

    if ((flags & 8u) != 0u && matte > 0.02f) {
        bgBlurAmt *= (1.0f - smoothstep(0.08f, 0.92f, matte));
    }

    float3 compLin = mix(sharpLin, bgB.rgb, bgBlurAmt);

    if (fgB.a > 0.01f) {
        float fgBlend = saturate(fgB.a * smoothstep(0.0f, 3.0f * resScale, max(0.0f, signedCoC) + fgB.a * 4.0f * resScale));
        if ((flags & 8u) != 0u && signedCoC < 6.0f * resScale) {
            fgBlend *= (1.0f - smoothstep(0.25f, 0.78f, matte));
        }
        compLin = compLin * (1.0f - fgBlend) + fgB.rgb * (fgBlend / max(0.01f, fgB.a));
    }

    if (p.filmStock == 2u) {
        float3 halo = float3(0.0f);
        const int hOff[8][2] = {{-5,0},{5,0},{0,-5},{0,5},{-4,-4},{4,-4},{-4,4},{4,4}};
        for (int i = 0; i < 8; ++i) {
            float3 hl = evaluateLinearStudioColor(fullRGB, deltaLeft, deltaRight, s, uv + float2(float(hOff[i][0]), float(hOff[i][1])) * resScale * inv, p, true);
            float lm = dot(hl, float3(0.22897f, 0.69174f, 0.07929f));
            halo += max(float3(0.0f), hl - 0.90f) * smoothstep(0.90f, 2.6f, lm);
        }
        compLin += (halo * 0.125f) * float3(1.0f, 0.24f, 0.05f) * 0.42f;
    }

    if (p.studioFalloff > 0.01f) {
        float bgDist = saturate((p.focusDisparityPx - disp) / max(6.0f, 18.0f * resScale));
        if ((flags & 8u) != 0u) bgDist *= (1.0f - matte);
        compLin *= mix(1.0f, 1.0f - p.studioFalloff * 0.62f, bgDist);
    }

    float3 gradedHDR = applyOpticalFilmStock(compLin * expMul, p.filmStock, p.hdrHeadroom, float2(gid), p.grainAmount);
    outHDR.write(float4(gradedHDR, 1.0f), gid);
}

// ============================================================================
// MARK: - 7. Outer OLED 8x EDR Studio Catchlight & Active Fill Shaders
// ============================================================================

struct EDROLEDUniforms {
    int mode;            // 0=off, 1=softbox, 3=quadLeft, 4=quadRight, 20=ring, 21=octabox, 22=twinStrips, 24=clear
    float edrBoost;
    float stripAxisFlag; // 1 when cover screen is rotated sideways so twin strips flank subject left/right
    float pad0;
    float4 tintAndAspect; // .rgb = tintRGB, .w = height/width aspect ratio
};

struct FullscreenVSOut {
    float4 pos [[position]];
    float2 uv;
};

vertex FullscreenVSOut edr_oled_vs(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    float2 uvs[3]       = { float2(0.0, 1.0),   float2(2.0, 1.0),  float2(0.0, -1.0) };
    FullscreenVSOut o;
    o.pos = float4(positions[vid], 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

fragment float4 edr_oled_fs(FullscreenVSOut in [[stage_in]], constant EDROLEDUniforms &u [[buffer(0)]]) {
    float2 uv = in.uv;
    float aspect = clamp(u.tintAndAspect.w, 0.35f, 3.0f);
    float3 col = u.tintAndAspect.rgb * u.edrBoost;
    float3 rgb = float3(0.0);
    float alpha = 1.0f;

    if (u.mode == 1) {
        rgb = col;
    } else if (u.mode == 3) {
        rgb = (uv.x < 0.5f) ? col : float3(0.0);
    } else if (u.mode == 4) {
        rgb = (uv.x >= 0.5f) ? col : float3(0.0);
    } else if (u.mode == 20) {
        // Isotropic circular 8x EDR studio ring catchlight in both portrait and landscape
        float minHalf = 0.5f * min(1.0f, aspect);
        float2 p = (uv - 0.5f) * float2(1.0f, aspect);
        float d = length(p) / max(0.1f, minHalf);
        float border = smoothstep(0.76f, 0.87f, d);
        rgb = col * border;
        alpha = border;
    } else if (u.mode == 21) {
        float minHalf = 0.5f * min(1.0f, aspect);
        float2 p = abs(uv - 0.5f) * float2(1.0f, aspect) / max(0.1f, minHalf);
        float oct = max(max(p.x, p.y), (p.x + p.y) * 0.70710678f);
        float border = smoothstep(0.76f, 0.86f, oct);
        rgb = col * border;
        alpha = border;
    } else if (u.mode == 22) {
        float edgeAxis = (u.stripAxisFlag > 0.5f) ? abs(uv.y - 0.5f) : abs(uv.x - 0.5f);
        float border = smoothstep(0.35f, 0.40f, edgeAxis);
        rgb = col * border;
        alpha = border;
    } else if (u.mode == 24) {
        rgb = float3(0.0);
        alpha = 0.0f;
    }
    return float4(rgb * alpha, alpha);
}

// ============================================================================
// MARK: - 8. Zero-Copy 60fps Extended Linear Display P3 Live Viewport Blit
// ============================================================================

struct LiveViewportUniforms {
    float scaleX;
    float scaleY;
    uint isLinear;
    uint pad0;
};

vertex FullscreenVSOut live_viewport_vs(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    float2 uvs[3]       = { float2(0.0, 1.0),   float2(2.0, 1.0),  float2(0.0, -1.0) };
    FullscreenVSOut o;
    o.pos = float4(positions[vid], 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

fragment float4 live_viewport_fs(
    FullscreenVSOut in [[stage_in]],
    texture2d<float, access::sample> srcTex [[texture(0)]],
    constant LiveViewportUniforms &u [[buffer(0)]]
) {
    float2 uv = (in.uv - 0.5f) * float2(u.scaleX, u.scaleY) + 0.5f;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float3 c = max(float3(0.0f), srcTex.sample(s, uv).rgb);
    float3 p3Lin = select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f);
    float3 lin = (u.isLinear != 0u) ? c : p3Lin;
    return float4(lin, 1.0f);
}
