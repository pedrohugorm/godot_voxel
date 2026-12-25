#include "voxel_gullies.h"
#include <cmath>
#include <limits>

namespace zylann::voxel {

static thread_local float g_gullies_finest = 0.f;
static thread_local int g_gullies_tiles = 0;

GulliesFinest::GulliesFinest(float finest) : _before(g_gullies_finest) {
	g_gullies_finest = finest;
	++g_gullies_tiles;
}

GulliesFinest::~GulliesFinest() {
	g_gullies_finest = _before;
	--g_gullies_tiles;
}

bool gullies_in_tile() {
	return g_gullies_tiles > 0;
}

static thread_local const double *g_gullies_box = nullptr;

GulliesBox::GulliesBox(double x0, double y0, double z0, double x1, double y1, double z1) :
		_box{ x0, y0, z0, x1, y1, z1 }, _before(g_gullies_box) {
	g_gullies_box = _box;
}

GulliesBox::~GulliesBox() {
	g_gullies_box = _before;
}

const double *GulliesBox::now() {
	return g_gullies_box;
}

float gullies_finest() {
	return g_gullies_finest;
}

namespace {

// a thread's, its arrays kept for its next solve
struct KeptState {
	std::vector<GulliesKept::Node> nodes;
	unsigned int used = 0;
	unsigned int capacity = 0; // 0: nothing is kept
	const uint32_t *ids = nullptr;
	unsigned int count = 0;
};
thread_local KeptState g_kept;

bool same_settings(const GulliesSettings &a, const GulliesSettings &b) {
	return a.amplitude == b.amplitude && a.step == b.step && a.depth == b.depth && a.size == b.size &&
			a.stripes == b.stripes && a.octaves == b.octaves && a.gain == b.gain && a.lacunarity == b.lacunarity &&
			a.slope == b.slope && a.follow == b.follow && a.detail == b.detail && a.weight == b.weight &&
			a.valley == b.valley && a.peak == b.peak && a.round_ridges == b.round_ridges &&
			a.round_creases == b.round_creases && a.seed == b.seed;
}

} // namespace

GulliesKept::GulliesKept(unsigned int capacity) {
	g_kept.capacity = capacity;
	g_kept.used = 0;
	g_kept.ids = nullptr;
}

GulliesKept::~GulliesKept() {
	g_kept.capacity = 0;
	g_kept.ids = nullptr;
}

void GulliesKept::clear() {
	g_kept.used = 0;
	g_kept.ids = nullptr;
}

void GulliesKept::look(const uint32_t *ids, unsigned int count) {
	g_kept.ids = ids;
	g_kept.count = count;
}

GulliesKept::Node *GulliesKept::of(
		const void *noise,
		const GulliesSettings &settings,
		unsigned int count,
		const uint32_t *&ids
) {
	KeptState &kept = g_kept;
	if (kept.capacity == 0 || kept.ids == nullptr || kept.count != count) {
		return nullptr;
	}
	ids = kept.ids;
	for (unsigned int i = 0; i < kept.used; ++i) {
		Node &n = kept.nodes[i];
		if (n.noise == noise && same_settings(n.settings, settings)) {
			return &n;
		}
	}
	if (kept.used == kept.nodes.size()) {
		kept.nodes.emplace_back();
	}
	Node &n = kept.nodes[kept.used++];
	n.noise = noise;
	n.settings = settings;
	// read nowhere yet: no place is near this one
	n.x.assign(kept.capacity, std::numeric_limits<float>::infinity());
	n.y.resize(kept.capacity);
	n.z.resize(kept.capacity);
	n.height.resize(kept.capacity);
	return &n;
}

int gullies_octaves(const GulliesSettings &s) {
	float width = s.size / s.stripes;
	int n = 0;
	while (n < s.octaves && width >= g_gullies_finest) {
		++n;
		width /= s.lacunarity;
	}
	return n;
}

static inline uint32_t gullies_hash(int32_t x, int32_t y, int32_t z, uint32_t seed) {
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

static inline float gullies_byte(uint32_t h, int k) {
	return float((h >> (8 * k)) & 255u) * (1.f / 255.f);
}

static inline float gullies_clamp01(float a) {
	return a < 0.f ? 0.f : (a > 1.f ? 1.f : a);
}

// a cosine-like wave of period 1 (+1 at 0, -1 at a half), made of two cubics
static inline float gullies_wave(float t) {
	t = t - std::floor(t);
	float a = 2.f * t - 1.f;
	a = a < 0.f ? -a : a;
	return 2.f * (a * a * (3.f - 2.f * a)) - 1.f;
}

// how much of an octave shows where the slope under it is t (0-1): rises at once, levels at 1; `round` flattens its foot,
// which rounds the ridge or crease it makes
static inline float gullies_mask(float t, float round) {
	const float u = 1.f - gullies_clamp01(t);
	const float e = 1.f - u * u;
	if (!(round > 0.f)) {
		return e;
	}
	const float v = e < round ? e * e / (2.f * round) : e - 0.5f * round;
	return v / (1.f - 0.5f * round);
}

float gullies_height(const GulliesSettings &s, float x, float y, float z, float n0, float gx, float gy, float gz) {
	const float base = s.amplitude * n0;
	const float r = std::sqrt(x * x + y * y + z * z);
	if (s.octaves <= 0 || !(r > 0.f)) {
		return base;
	}
	const float ux = x / r;
	const float uy = y / r;
	const float uz = z / r;

	// where the base stands between a valley floor (-1) and a summit (1)
	float target = 2.f * gullies_clamp01((n0 - s.valley) / (s.peak - s.valley)) - 1.f;

	// the base's slope in the sphere's tangent plane: its direction, taken `follow` steep whatever it is
	const float radial = gx * ux + gy * uy + gz * uz;
	float tx = gx - radial * ux;
	float ty = gy - radial * uy;
	float tz = gz - radial * uz;
	const float slope = std::sqrt(tx * tx + ty * ty + tz * tz);
	const float rounding = s.round_creases + (s.round_ridges - s.round_creases) * (0.5f * target + 0.5f);
	float mask = gullies_mask(slope / s.slope, rounding);
	const float k = slope > 0.f ? s.follow / slope : 0.f;
	tx *= k;
	ty *= k;
	tz *= k;

	float sum = 0.f;
	float amp = s.depth;
	float freq = 1.f / s.size;
	float scale = 1.f;
	for (int o = 0; o < s.octaves; ++o) {
		const float steep = std::sqrt(tx * tx + ty * ty + tz * tz);
		float wave = 0.f;
		float side = 0.f;
		if (steep > 0.f && mask > 0.f) {
			// across the slope (up x downhill), unit: the stripes vary along it, so their lines run downhill
			const float inv = 1.f / steep;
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

			float csum = 0.f;
			float ssum = 0.f;
			float wsum = 0.f;
			for (int i = -1; i <= 1; ++i) {
				// the least a cell's point (in the middle half of its cell) can be away along each axis: the far
				// cells are left without a hash
				float ax = fx - (float(i) + 0.5f);
				ax = (ax < 0.f ? -ax : ax) - 0.25f;
				ax = ax > 0.f ? ax * ax : 0.f;
				if (ax >= 1.5625f) {
					continue;
				}
				for (int j = -1; j <= 1; ++j) {
					float ay = fy - (float(j) + 0.5f);
					ay = (ay < 0.f ? -ay : ay) - 0.25f;
					ay = ax + (ay > 0.f ? ay * ay : 0.f);
					if (ay >= 1.5625f) {
						continue;
					}
					for (int l = -1; l <= 1; ++l) {
						float az = fz - (float(l) + 0.5f);
						az = (az < 0.f ? -az : az) - 0.25f;
						az = ay + (az > 0.f ? az * az : 0.f);
						if (az >= 1.5625f) {
							continue;
						}
						const uint32_t hh = gullies_hash(ix + i, iy + j, iz + l, seed);
						const float px = fx - (float(i) + 0.25f + 0.5f * gullies_byte(hh, 0));
						const float py = fy - (float(j) + 0.25f + 0.5f * gullies_byte(hh, 1));
						const float pz = fz - (float(l) + 0.25f + 0.5f * gullies_byte(hh, 2));
						const float d2 = px * px + py * py + pz * pz;
						float w = 1.f - d2 * (1.f / 1.5625f);
						if (!(w > 0.f)) {
							continue;
						}
						w = w * w * w;
						const float t = (px * dx + py * dy + pz * dz) * s.stripes;
						csum += gullies_wave(t) * w;
						ssum += gullies_wave(t - 0.25f) * w;
						wsum += w;
					}
				}
			}
			if (wsum > 0.f) {
				wave = csum / wsum;
				side = ssum / wsum;
				// the pair back to length 1 where the cells agree by half or more; weaker ones doubled, so nothing spikes
				const float len = std::sqrt(wave * wave + side * side);
				const float n = len > 0.5f ? 1.f / len : 2.f;
				wave *= n;
				side *= n;
			}
			// the straight side of this gully joins the slope the next octave follows (a triangle wave's slope)
			const float gs = (side > 0.f ? -4.f : 4.f) * amp * freq * s.stripes;
			tx += gs * dx;
			ty += gs * dy;
			tz += gs * dz;
		}
		const float faded = target + (wave * s.weight - target) * mask;
		sum += amp * faded;
		target = faded;

		// what the next octave may touch: not this one's ridges and creases, nor what was already kept
		const float left = 1.f - gullies_clamp01(mask);
		const float kept = left + (left * left - left) * (s.detail - 1.f);
		scale *= s.lacunarity;
		float ro = (s.round_creases + (s.round_ridges - s.round_creases) * (0.5f * faded + 0.5f)) * scale;
		ro = ro > 1.f ? 1.f : ro;
		mask = (1.f - kept) * gullies_mask(side < 0.f ? -side : side, ro);
		amp *= s.gain;
		freq *= s.lacunarity;
	}
	return base + sum;
}

} // namespace zylann::voxel
