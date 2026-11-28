#include "voxel_sparse_mask.h"
#include <cmath>
#include <cstring>

namespace zylann::voxel {

static inline int clampi(int v, int lo, int hi) {
	return v < lo ? lo : (v > hi ? hi : v);
}

static inline int32_t read_i32(const uint8_t *p) {
	int32_t v;
	std::memcpy(&v, p, 4); // little endian on every platform the game ships on
	return v;
}

void SparseMaskData::mark(int face, int level, int x, int y) {
	_has_level[level] = true;
	const int c = 1 << COVER_LEVEL;
	if (level >= COVER_LEVEL) {
		const int shift = level - COVER_LEVEL;
		_cover[face][x >> shift][y >> shift] = true;
	} else {
		const int span = 1 << (COVER_LEVEL - level);
		for (int i = 0; i < span; ++i) {
			for (int j = 0; j < span; ++j) {
				const int cx = x * span + i;
				const int cy = y * span + j;
				if (cx < c && cy < c) {
					_cover[face][cx][cy] = true;
				}
			}
		}
	}
}

bool SparseMaskData::load(const uint8_t *bytes, int count) {
	if (count < 0) {
		return false;
	}
	const int entry = ENTRY;
	_texels.resize(size_t(count) * TILE * TILE);
	const uint8_t *p = bytes;
	for (int i = 0; i < count; ++i) {
		const int face = p[0];
		const int level = p[1];
		const int x = read_i32(p + 2);
		const int y = read_i32(p + 6);
		if (face > 5 || level > MAX_LEVEL || x < 0 || y < 0 || x >= (1 << level) || y >= (1 << level)) {
			return false;
		}
		std::memcpy(_texels.data() + size_t(i) * TILE * TILE, p + 10, TILE * TILE);
		_tiles[key(face, level, x, y)] = uint32_t(i) * TILE * TILE;
		mark(face, level, x, y);
		p += entry;
	}
	return true;
}

float SparseMaskData::sample(float x, float y, float z) const {
	if (_tiles.size() == 0) {
		return 0.f;
	}
	const float ax = std::fabs(x);
	const float ay = std::fabs(y);
	const float az = std::fabs(z);
	int face;
	float sc, tc, ma;
	if (ax >= ay && ax >= az) {
		ma = ax;
		if (x > 0.f) {
			face = 0; sc = -z; tc = -y;
		} else {
			face = 1; sc = z; tc = -y;
		}
	} else if (ay >= az) {
		ma = ay;
		if (y > 0.f) {
			face = 2; sc = x; tc = z;
		} else {
			face = 3; sc = x; tc = -z;
		}
	} else {
		ma = az;
		if (z > 0.f) {
			face = 4; sc = x; tc = -y;
		} else {
			face = 5; sc = -x; tc = -y;
		}
	}
	if (ma <= 0.f) {
		return 0.f;
	}
	const float s = (sc / ma + 1.f) * 0.5f;
	const float t = (tc / ma + 1.f) * 0.5f;
	const int cn = 1 << COVER_LEVEL;
	const int ci = clampi(int(std::floor(s * float(cn))), 0, cn - 1);
	const int cj = clampi(int(std::floor(t * float(cn))), 0, cn - 1);
	if (!_cover[face][ci][cj]) {
		return 0.f;
	}
	for (int level = MAX_LEVEL; level >= 0; --level) {
		if (!_has_level[level]) {
			continue;
		}
		const int n = 1 << level;
		const float fs = s * float(n);
		const float ft = t * float(n);
		const int tx = clampi(int(std::floor(fs)), 0, n - 1);
		const int ty = clampi(int(std::floor(ft)), 0, n - 1);
		auto it = _tiles.find(key(face, level, tx, ty));
		if (it == _tiles.end()) {
			continue;
		}
		const uint8_t *tile = _texels.data() + it->second;
		const float u = (fs - float(tx)) * float(TILE) - 0.5f;
		const float v = (ft - float(ty)) * float(TILE) - 0.5f;
		const int x0 = int(std::floor(u));
		const int y0 = int(std::floor(v));
		const float fx = u - float(x0);
		const float fy = v - float(y0);
		const int xa = clampi(x0, 0, TILE - 1), xb = clampi(x0 + 1, 0, TILE - 1);
		const int ya = clampi(y0, 0, TILE - 1), yb = clampi(y0 + 1, 0, TILE - 1);
		const float k = 1.f / 255.f;
		const float t00 = float(tile[ya * TILE + xa]) * k;
		const float t10 = float(tile[ya * TILE + xb]) * k;
		const float t01 = float(tile[yb * TILE + xa]) * k;
		const float t11 = float(tile[yb * TILE + xb]) * k;
		const float a = t00 + (t10 - t00) * fx;
		const float b = t01 + (t11 - t01) * fx;
		return a + (b - a) * fy;
	}
	return 0.f;
}

} // namespace zylann::voxel
