#include "voxel_erosion.h"
#include <cmath>

namespace zylann::voxel {

static inline uint32_t erosion_hash(int32_t x, int32_t y, int32_t z, uint32_t seed) {
	uint32_t h = seed * 0x9E3779B1u;
	h ^= uint32_t(x) * 0x85EBCA77u;
	h = (h << 13) | (h >> 19);
	h *= 0xC2B2AE3Du;
	h ^= uint32_t(y) * 0x27D4EB2Fu;
	h = (h << 13) | (h >> 19);
	h *= 0x165667B1u;
	h ^= uint32_t(z) * 0x85EBCA77u;
	h = (h << 13) | (h >> 19);
	h *= 0xC2B2AE3Du;
	h ^= h >> 16;
	h *= 0x7FEB352Du;
	h ^= h >> 15;
	return h;
}

static inline float erosion_byte(uint32_t h, int k) {
	return float((h >> (8 * k)) & 255u) * (1.f / 255.f);
}

static inline float erosion_smooth(float a) {
	return a * a * (3.f - 2.f * a);
}

float erosion_height(const ZN_FastNoiseLite &noise, const ErosionSettings &s, float x, float y, float z) {
	const float n0 = noise.get_noise_3d(x, y, z);
	float height = s.amplitude * n0;
	if (!(s.strength > 0.f) || s.octaves <= 0) {
		return height;
	}
	// the base noise's slope (m/m), by forward differences
	const float k = s.amplitude / s.step;
	float gx = (noise.get_noise_3d(x + s.step, y, z) - n0) * k;
	float gy = (noise.get_noise_3d(x, y + s.step, z) - n0) * k;
	float gz = (noise.get_noise_3d(x, y, z + s.step) - n0) * k;
	const float r = std::sqrt(x * x + y * y + z * z);
	if (!(r > 0.f)) {
		return height;
	}
	const float ux = x / r;
	const float uy = y / r;
	const float uz = z / r;

	float amp = s.depth;
	float freq = 1.f / s.size;
	for (int o = 0; o < s.octaves; ++o) {
		// the slope in the sphere's tangent plane
		const float radial = gx * ux + gy * uy + gz * uz;
		const float tx = gx - radial * ux;
		const float ty = gy - radial * uy;
		const float tz = gz - radial * uz;
		const float slope = std::sqrt(tx * tx + ty * ty + tz * tz);
		if (!(slope > 0.f)) {
			break;
		}
		float fade = (slope - s.slope_lo) / (s.slope_hi - s.slope_lo);
		fade = fade < 0.f ? 0.f : (fade > 1.f ? 1.f : fade);
		fade = erosion_smooth(fade) * s.strength;

		// across the slope (up × downhill), unit: the stripes vary along it, so their lines run downhill
		const float inv = 1.f / slope;
		const float dx = (uy * tz - uz * ty) * inv;
		const float dy = (uz * tx - ux * tz) * inv;
		const float dz = (ux * ty - uy * tx) * inv;

		const float qx = x * freq;
		const float qy = y * freq;
		const float qz = z * freq;
		const float cx = std::floor(qx);
		const float cy = std::floor(qy);
		const float cz = std::floor(qz);
		const int32_t ix = int32_t(cx);
		const int32_t iy = int32_t(cy);
		const int32_t iz = int32_t(cz);
		const float fx = qx - cx;
		const float fy = qy - cy;
		const float fz = qz - cz;
		const uint32_t seed = uint32_t(s.seed) + uint32_t(o) * 1013u;

		float val = 0.f;
		float der = 0.f;
		float wsum = 0.f;
		for (int i = -1; i <= 1; ++i) {
			for (int j = -1; j <= 1; ++j) {
				for (int l = -1; l <= 1; ++l) {
					const uint32_t hh = erosion_hash(ix + i, iy + j, iz + l, seed);
					// from the cell's point (jittered inside the middle half of the cell) to q, in cells
					const float px = fx - (float(i) + 0.25f + 0.5f * erosion_byte(hh, 0));
					const float py = fy - (float(j) + 0.25f + 0.5f * erosion_byte(hh, 1));
					const float pz = fz - (float(l) + 0.25f + 0.5f * erosion_byte(hh, 2));
					const float d2 = px * px + py * py + pz * pz;
					float w = 1.f - d2 * (1.f / 2.25f);
					if (!(w > 0.f)) {
						continue;
					}
					w = w * w * w;
					// a cosine-like wave along d, `stripes` periods per cell: +1 at the cell's point, −1 half a period away
					const float mag = (px * dx + py * dy + pz * dz) * s.stripes;
					const float t = mag - std::floor(mag);
					const float zz = 2.f * t - 1.f;
					const float az = zz < 0.f ? -zz : zz;
					val += (2.f * erosion_smooth(az) - 1.f) * w;
					const float dwave = 24.f * az * (1.f - az);
					der += (zz < 0.f ? -dwave : dwave) * w;
					wsum += w;
				}
			}
		}
		if (wsum > 0.f) {
			val = val / wsum;
			der = der / wsum;
		}
		height += amp * fade * val;
		// this octave's slope joins the slope the next one follows
		const float gs = amp * fade * der * s.stripes * freq * s.branch;
		gx += gs * dx;
		gy += gs * dy;
		gz += gs * dz;
		amp *= s.gain;
		freq *= s.lacunarity;
	}
	return height;
}

} // namespace zylann::voxel
