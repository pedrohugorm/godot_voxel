#include "voxel_site_field.h"
#include <cmath>

namespace zylann::voxel {

// Every float operation is its own statement, in the order World/Sites/SiteField.cs does it: clang contracts a*b + c
// into a fused multiply-add only within one expression, and the C# JIT never does, so the two stay bit-identical.

bool SiteFieldData::load(const float *rows, int row_count) {
	if (row_count < 1) {
		return false;
	}
	const int count = int(rows[0]);
	_cell = rows[1];
	if (count != row_count - 1 || !(_cell > 0.f) || !(_cell <= 4.f)) {
		return false;
	}
	_sites.resize(count);
	for (int i = 0; i < count; ++i) {
		const float *r = rows + (i + 1) * ROW;
		Site &s = _sites[i];
		s.dx = r[0];
		s.dy = r[1];
		s.dz = r[2];
		s.pad = r[3];
		s.floor = r[4];
		s.radius = r[5];
		s.outer = r[6];
		s.cut = r[7];
		s.fill = r[8];
		s.priority = r[9];
		s.top = r[10];
		if (!(s.pad > 0.f) || !(s.outer >= s.radius) || !(s.radius > 0.f)) {
			return false;
		}
		// every cell the footprint's cap may touch: its direction ± the cap's size in direction units
		const float cap = s.outer / s.pad;
		const int64_t x0 = int64_t(std::floor((s.dx - cap) / _cell)), x1 = int64_t(std::floor((s.dx + cap) / _cell));
		const int64_t y0 = int64_t(std::floor((s.dy - cap) / _cell)), y1 = int64_t(std::floor((s.dy + cap) / _cell));
		const int64_t z0 = int64_t(std::floor((s.dz - cap) / _cell)), z1 = int64_t(std::floor((s.dz + cap) / _cell));
		if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 512) {
			return false;
		}
		for (int64_t x = x0; x <= x1; ++x) {
			for (int64_t y = y0; y <= y1; ++y) {
				for (int64_t z = z0; z <= z1; ++z) {
					_cells[pack(x, y, z)].push_back(uint32_t(i));
				}
			}
		}
	}
	_reach.resize(count);
	for (int i = 0; i < count; ++i) {
		const Site &s = _sites[i];
		const float below = s.pad - s.floor;
		const float above = s.top - s.pad;
		const float v = below > above ? below : above;
		const float reach = std::sqrt(s.outer * s.outer + v * v) + 1.f;
		_reach[i] = reach;
		const float cx = s.dx * s.pad, cy = s.dy * s.pad, cz = s.dz * s.pad;
		const int64_t x0 = int64_t(std::floor((cx - reach) / RANGE_CELL)), x1 = int64_t(std::floor((cx + reach) / RANGE_CELL));
		const int64_t y0 = int64_t(std::floor((cy - reach) / RANGE_CELL)), y1 = int64_t(std::floor((cy + reach) / RANGE_CELL));
		const int64_t z0 = int64_t(std::floor((cz - reach) / RANGE_CELL)), z1 = int64_t(std::floor((cz + reach) / RANGE_CELL));
		for (int64_t x = x0; x <= x1; ++x) {
			for (int64_t y = y0; y <= y1; ++y) {
				for (int64_t z = z0; z <= z1; ++z) {
					_range_cells[pack(x, y, z)].push_back(uint32_t(i));
				}
			}
		}
	}
	return true;
}

bool SiteFieldData::reaches(const Site &s, math::Interval x, math::Interval y, math::Interval z) const {
	const float reach = _reach[&s - _sites.data()];
	const float cx = s.dx * s.pad, cy = s.dy * s.pad, cz = s.dz * s.pad;
	const float qx = cx < x.min ? x.min - cx : (cx > x.max ? cx - x.max : 0.f);
	const float qy = cy < y.min ? y.min - cy : (cy > y.max ? cy - y.max : 0.f);
	const float qz = cz < z.min ? z.min - cz : (cz > z.max ? cz - z.max : 0.f);
	return qx * qx + qy * qy + qz * qz <= reach * reach;
}

int64_t SiteFieldData::cell_key(float nx, float ny, float nz) const {
	const float fx = nx / _cell;
	const float fy = ny / _cell;
	const float fz = nz / _cell;
	return pack(int64_t(std::floor(fx)), int64_t(std::floor(fy)), int64_t(std::floor(fz)));
}

float SiteFieldData::sample(float x, float y, float z, int output) const {
	if (_sites.empty()) {
		return 0.f;
	}
	const float xx = x * x;
	const float yy = y * y;
	const float zz = z * z;
	float r2 = xx + yy;
	r2 = r2 + zz;
	const float r = std::sqrt(r2);
	if (!(r > 0.f)) {
		return 0.f;
	}
	const float nx = x / r;
	const float ny = y / r;
	const float nz = z / r;
	auto it = _cells.find(cell_key(nx, ny, nz));
	if (it == _cells.end()) {
		return 0.f;
	}
	// the sites holding the point, folded in list order (a parent always comes before its sub-sites): the first sets
	// the pad, floor and weights; each later one pulls the pad and floor toward its own by its weight, so a sub-site's
	// skirt blends into its parent's pad, and the weights take the larger
	bool any = false;
	float pad = 0.f, floor_r = 0.f, wc = 0.f, wf = 0.f;
	for (const uint32_t i : it->second) {
		const Site &s = _sites[i];
		const float ddx = nx - s.dx;
		const float ddy = ny - s.dy;
		const float ddz = nz - s.dz;
		const float a = ddx * ddx;
		const float b = ddy * ddy;
		const float c = ddz * ddz;
		float d2 = a + b;
		d2 = d2 + c;
		const float chord = std::sqrt(d2);
		const float t = chord * s.pad;
		if (!(t < s.outer)) {
			continue;
		}
		float w = 1.f;
		if (t > s.radius) {
			const float num = t - s.radius;
			const float den = s.outer - s.radius;
			float u = num / den;
			u = u < 0.f ? 0.f : (u > 1.f ? 1.f : u);
			const float uu = u * u;
			const float two_u = 2.f * u;
			const float k = 3.f - two_u;
			const float sm = uu * k;
			w = 1.f - sm;
		}
		const float cw = s.cut * w;
		const float fw = s.fill * w;
		if (!any) {
			any = true;
			pad = s.pad;
			floor_r = s.floor;
			wc = cw;
			wf = fw;
		} else {
			const float dp = s.pad - pad;
			const float dpw = dp * w;
			pad = pad + dpw;
			const float df = s.floor - floor_r;
			const float dfw = df * w;
			floor_r = floor_r + dfw;
			wc = cw > wc ? cw : wc;
			wf = fw > wf ? fw : wf;
		}
	}
	switch (output) {
		case 0:
			return pad;
		case 1:
			return floor_r;
		case 2:
			return wc;
		case 3:
			return wf;
		default:
			return 0.f;
	}
}

math::Interval SiteFieldData::range(math::Interval x, math::Interval y, math::Interval z, int output) const {
	bool any = false;
	float lo = 0.f, hi = 0.f;
	auto consider = [&](const Site &s) {
		// the site's reach: around the pad, out to the footprint's edge and from its fill floor to the highest ground
		if (!reaches(s, x, y, z)) {
			return;
		}
		any = true;
		const float val = output == 0 ? s.pad : (output == 1 ? s.floor : (output == 2 ? s.cut : s.fill));
		lo = val < lo ? val : lo;
		hi = val > hi ? val : hi;
	};
	const int64_t x0 = int64_t(std::floor(x.min / RANGE_CELL)), x1 = int64_t(std::floor(x.max / RANGE_CELL));
	const int64_t y0 = int64_t(std::floor(y.min / RANGE_CELL)), y1 = int64_t(std::floor(y.max / RANGE_CELL));
	const int64_t z0 = int64_t(std::floor(z.min / RANGE_CELL)), z1 = int64_t(std::floor(z.max / RANGE_CELL));
	if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) <= 64) {
		// a block's box: only the sites in the cells it overlaps (a site in several of them is looked at again,
		// which changes nothing)
		for (int64_t cx = x0; cx <= x1; ++cx) {
			for (int64_t cy = y0; cy <= y1; ++cy) {
				for (int64_t cz = z0; cz <= z1; ++cz) {
					auto it = _range_cells.find(pack(cx, cy, cz));
					if (it == _range_cells.end()) {
						continue;
					}
					for (const uint32_t i : it->second) {
						consider(_sites[i]);
					}
				}
			}
		}
	} else {
		for (const Site &s : _sites) {
			consider(s);
		}
	}
	if (!any) {
		return math::Interval(0.f, 0.f);
	}
	return math::Interval(lo, hi);
}

} // namespace zylann::voxel
