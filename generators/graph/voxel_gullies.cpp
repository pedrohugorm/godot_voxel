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

static thread_local GulliesRough *g_gullies_rough = nullptr;
// a thread's grids, their memory kept for its next box
static thread_local std::vector<std::unique_ptr<GulliesRough::Grid>> g_rough_grids;
static thread_local unsigned int g_rough_used = 0;

GulliesRough::GulliesRough(double x0, double y0, double z0, double x1, double y1, double z1, double spacing) :
		_box{ x0, y0, z0, x1, y1, z1 }, _spacing(spacing), _before(g_gullies_rough) {
	g_gullies_rough = this;
	g_rough_used = 0;
}

GulliesRough::~GulliesRough() {
	g_gullies_rough = _before;
	g_rough_used = 0;
}

GulliesRough *GulliesRough::now() {
	return g_gullies_rough;
}

bool GulliesRough::fits(double x0, double y0, double z0, double x1, double y1, double z1) {
	const double away = 0.25 * ((x0 + x1) * (x0 + x1) + (y0 + y1) * (y0 + y1) + (z0 + z1) * (z0 + z1));
	const double across = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0);
	return away >= 400.0 * across;
}

GulliesRough::Grid *GulliesRough::of(uint32_t serial, double radius) {
	for (unsigned int i = 0; i < g_rough_used; ++i) {
		if (g_rough_grids[i]->serial == serial) {
			return g_rough_grids[i].get();
		}
	}
	double lo[3];
	double hi[3];
	double mid[3];
	for (int a = 0; a < 3; ++a) {
		mid[a] = 0.5 * (_box[a] + _box[a + 3]);
	}
	int up = 0;
	for (int a = 1; a < 3; ++a) {
		if (std::abs(mid[a]) > std::abs(mid[up])) {
			up = a;
		}
	}
	for (int c = 0; c < 8; ++c) {
		const double q[3] = { _box[(c & 1) * 3], _box[((c >> 1) & 1) * 3 + 1], _box[((c >> 2) & 1) * 3 + 2] };
		const double k = radius / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
		for (int a = 0; a < 3; ++a) {
			lo[a] = c == 0 || q[a] * k < lo[a] ? q[a] * k : lo[a];
			hi[a] = c == 0 || q[a] * k > hi[a] ? q[a] * k : hi[a];
		}
	}
	const int u = (up + 1) % 3;
	const int v = (up + 2) % 3;
	// a point more each way, for what floats and the sphere's curve leave uncertain
	const double i0 = std::floor(lo[u] / _spacing) - 1.0;
	const double j0 = std::floor(lo[v] / _spacing) - 1.0;
	const double ni = std::floor(hi[u] / _spacing) + 3.0 - i0;
	const double nj = std::floor(hi[v] / _spacing) + 3.0 - j0;
	if (!(ni * nj <= 65536.0)) {
		return nullptr;
	}
	if (g_rough_used == g_rough_grids.size()) {
		g_rough_grids.push_back(std::make_unique<Grid>());
	}
	Grid &g = *g_rough_grids[g_rough_used++];
	g.serial = serial;
	g.up = up;
	g.sign = mid[up] < 0.0 ? -1.0 : 1.0;
	g.i0 = int32_t(i0);
	g.j0 = int32_t(j0);
	g.ni = int(ni);
	g.nj = int(nj);
	g.height.assign(size_t(g.ni) * g.nj, std::numeric_limits<float>::quiet_NaN());
	return &g;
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

// a cell's hash, an axis at a time: what the cells of one row share is worked out once
static inline uint32_t gullies_hash_x(int32_t x, uint32_t seed) {
	uint32_t h = seed * 0x9E3779B1u;
	h ^= uint32_t(x) * 0x85EBCA77u;
	h = (h << 13) | (h >> 19);
	return h * 0xC2B2AE3Du;
}

static inline uint32_t gullies_hash_y(uint32_t h, int32_t y) {
	h ^= uint32_t(y) * 0x27D4EB2Fu;
	h = (h << 13) | (h >> 19);
	return h * 0x165667B1u;
}

static inline uint32_t gullies_hash_z(uint32_t h, int32_t z) {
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

namespace {

// How many points are worked out side by side. Every loop over them is plain, with a choice in place of a branch, so the
// compiler turns it into vector instructions; each point goes through the same operations in the same order as it would
// alone, so what it gives does not depend on its neighbours.
constexpr int LANES = 16;

struct Lanes {
	float v[LANES];
	inline float &operator[](int k) {
		return v[k];
	}
	inline const float &operator[](int k) const {
		return v[k];
	}
};

// how far (in cells, squared) a point can be from this cell's own along one axis at least: the cell's point is in the
// middle half of it
inline void gullies_least(const Lanes &f, int i, const Lanes *before, Lanes &out) {
	const float middle = float(i) + 0.5f;
	for (int k = 0; k < LANES; ++k) {
		float a = f[k] - middle;
		a = (a < 0.f ? -a : a) - 0.25f;
		a = a > 0.f ? a * a : 0.f;
		out[k] = before == nullptr ? a : before->v[k] + a;
	}
}

inline bool gullies_any_near(const Lanes &a) {
	int any = 0;
	for (int k = 0; k < LANES; ++k) {
		any |= int(a[k] < 1.5625f);
	}
	return any != 0;
}

void gullies_lanes(
		const GulliesSettings &s,
		const Lanes &x,
		const Lanes &y,
		const Lanes &z,
		const Lanes &n0,
		const Lanes &gx,
		const Lanes &gy,
		const Lanes &gz,
		Lanes &out
) {
	Lanes ux, uy, uz, target, mask, tx, ty, tz, sum;
	for (int k = 0; k < LANES; ++k) {
		const float r = std::sqrt(x[k] * x[k] + y[k] * y[k] + z[k] * z[k]);
		ux[k] = x[k] / r;
		uy[k] = y[k] / r;
		uz[k] = z[k] / r;
		// where the base stands between a valley floor (-1) and a summit (1)
		target[k] = 2.f * gullies_clamp01((n0[k] - s.valley) / (s.peak - s.valley)) - 1.f;
		// the base's slope in the sphere's tangent plane: its direction, taken `follow` steep whatever it is
		const float radial = gx[k] * ux[k] + gy[k] * uy[k] + gz[k] * uz[k];
		const float ax = gx[k] - radial * ux[k];
		const float ay = gy[k] - radial * uy[k];
		const float az = gz[k] - radial * uz[k];
		const float slope = std::sqrt(ax * ax + ay * ay + az * az);
		const float rounding = s.round_creases + (s.round_ridges - s.round_creases) * (0.5f * target[k] + 0.5f);
		mask[k] = gullies_mask(slope / s.slope, rounding);
		const float over = s.follow / slope;
		const float f = slope > 0.f ? over : 0.f;
		tx[k] = ax * f;
		ty[k] = ay * f;
		tz[k] = az * f;
		sum[k] = 0.f;
	}

	float amp = s.depth;
	float freq = 1.f / s.size;
	float scale = 1.f;
	for (int o = 0; o < s.octaves; ++o) {
		Lanes dx, dy, dz, fx, fy, fz, csum, ssum, wsum;
		int32_t ix[LANES], iy[LANES], iz[LANES];
		int32_t on[LANES];
		const uint32_t seed = uint32_t(s.seed) + uint32_t(o) * 1013u;
		for (int k = 0; k < LANES; ++k) {
			const float steep = std::sqrt(tx[k] * tx[k] + ty[k] * ty[k] + tz[k] * tz[k]);
			on[k] = int32_t(steep > 0.f) & int32_t(mask[k] > 0.f);
			// across the slope (up x downhill), unit: the stripes vary along it, so their lines run downhill
			const float inv = 1.f / (steep > 0.f ? steep : 1.f);
			dx[k] = (uy[k] * tz[k] - uz[k] * ty[k]) * inv;
			dy[k] = (uz[k] * tx[k] - ux[k] * tz[k]) * inv;
			dz[k] = (ux[k] * ty[k] - uy[k] * tx[k]) * inv;
			const float qx = x[k] * freq;
			const float qy = y[k] * freq;
			const float qz = z[k] * freq;
			const float cx = std::floor(qx);
			const float cy = std::floor(qy);
			const float cz = std::floor(qz);
			ix[k] = int32_t(cx);
			iy[k] = int32_t(cy);
			iz[k] = int32_t(cz);
			fx[k] = qx - cx;
			fy[k] = qy - cy;
			fz[k] = qz - cz;
			csum[k] = 0.f;
			ssum[k] = 0.f;
			wsum[k] = 0.f;
		}
		for (int i = -1; i <= 1; ++i) {
			Lanes ax;
			gullies_least(fx, i, nullptr, ax);
			if (!gullies_any_near(ax)) {
				continue;
			}
			uint32_t hx[LANES];
			for (int k = 0; k < LANES; ++k) {
				hx[k] = gullies_hash_x(ix[k] + i, seed);
			}
			for (int j = -1; j <= 1; ++j) {
				Lanes ay;
				gullies_least(fy, j, &ax, ay);
				if (!gullies_any_near(ay)) {
					continue;
				}
				uint32_t hy[LANES];
				for (int k = 0; k < LANES; ++k) {
					hy[k] = gullies_hash_y(hx[k], iy[k] + j);
				}
				for (int l = -1; l <= 1; ++l) {
					Lanes az;
					gullies_least(fz, l, &ay, az);
					if (!gullies_any_near(az)) {
						continue;
					}
					for (int k = 0; k < LANES; ++k) {
						const uint32_t hh = gullies_hash_z(hy[k], iz[k] + l);
						const float px = fx[k] - (float(i) + 0.25f + 0.5f * gullies_byte(hh, 0));
						const float py = fy[k] - (float(j) + 0.25f + 0.5f * gullies_byte(hh, 1));
						const float pz = fz[k] - (float(l) + 0.25f + 0.5f * gullies_byte(hh, 2));
						const float d2 = px * px + py * py + pz * pz;
						float w = 1.f - d2 * (1.f / 1.5625f);
						w = w > 0.f ? w : 0.f;
						w = az[k] < 1.5625f ? w : 0.f;
						w = w * w * w;
						const float t = (px * dx[k] + py * dy[k] + pz * dz[k]) * s.stripes;
						csum[k] += gullies_wave(t) * w;
						ssum[k] += gullies_wave(t - 0.25f) * w;
						wsum[k] += w;
					}
				}
			}
		}
		scale *= s.lacunarity;
		for (int k = 0; k < LANES; ++k) {
			const bool some = wsum[k] > 0.f;
			const float all = some ? wsum[k] : 1.f;
			float wave = csum[k] / all;
			float side = ssum[k] / all;
			// the pair back to length 1 where the cells agree by half or more; weaker ones doubled, so nothing spikes
			const float len = std::sqrt(wave * wave + side * side);
			const float inv = 1.f / (len > 0.5f ? len : 1.f);
			const float n = len > 0.5f ? inv : 2.f;
			wave *= n;
			side *= n;
			const bool shows = on[k] != 0;
			wave = shows && some ? wave : 0.f;
			side = shows && some ? side : 0.f;
			// the straight side of this gully joins the slope the next octave follows (a triangle wave's slope)
			const float gs = (side > 0.f ? -4.f : 4.f) * amp * freq * s.stripes;
			tx[k] = shows ? tx[k] + gs * dx[k] : tx[k];
			ty[k] = shows ? ty[k] + gs * dy[k] : ty[k];
			tz[k] = shows ? tz[k] + gs * dz[k] : tz[k];

			const float faded = target[k] + (wave * s.weight - target[k]) * mask[k];
			sum[k] += amp * faded;
			target[k] = faded;

			// what the next octave may touch: not this one's ridges and creases, nor what was already kept
			const float left = 1.f - gullies_clamp01(mask[k]);
			const float kept = left + (left * left - left) * (s.detail - 1.f);
			float ro = (s.round_creases + (s.round_ridges - s.round_creases) * (0.5f * faded + 0.5f)) * scale;
			ro = ro > 1.f ? 1.f : ro;
			mask[k] = (1.f - kept) * gullies_mask(side < 0.f ? -side : side, ro);
		}
		amp *= s.gain;
		freq *= s.lacunarity;
	}
	for (int k = 0; k < LANES; ++k) {
		out[k] = s.amplitude * n0[k] + sum[k];
	}
}

} // namespace

void gullies_heights(
		const GulliesSettings &s,
		unsigned int count,
		const float *x,
		const float *y,
		const float *z,
		const float *n0,
		const float *gx,
		const float *gy,
		const float *gz,
		float *out
) {
	Lanes a[7];
	Lanes h;
	const float *from[7] = { x, y, z, n0, gx, gy, gz };
	for (unsigned int i = 0; i < count; i += LANES) {
		const int n = count - i < unsigned(LANES) ? int(count - i) : LANES;
		for (int c = 0; c < 7; ++c) {
			for (int k = 0; k < n; ++k) {
				a[c][k] = from[c][i + k];
			}
			// the last ones have the point before them beside them
			for (int k = n; k < LANES; ++k) {
				a[c][k] = a[c][n - 1];
			}
		}
		if (s.octaves > 0) {
			gullies_lanes(s, a[0], a[1], a[2], a[3], a[4], a[5], a[6], h);
		}
		for (int k = 0; k < n; ++k) {
			// the planet's very middle has no up, and no gullies
			const bool middle = !(a[0][k] * a[0][k] + a[1][k] * a[1][k] + a[2][k] * a[2][k] > 0.f);
			out[i + k] = s.octaves <= 0 || middle ? s.amplitude * a[3][k] : h[k];
		}
	}
}

} // namespace zylann::voxel
