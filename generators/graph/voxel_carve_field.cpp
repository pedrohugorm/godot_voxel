#include "voxel_carve_field.h"
#include "core/math/math_funcs.h"
#include <cmath>

namespace zylann::voxel {

// As in voxel_site_field.cpp: one float operation per statement, in World/Sites/CarveField.cs's order, so clang
// never fuses a multiply-add and the two stay bit-identical.

bool CarveFieldData::load(const float *s, int n, const uint16_t *bricks, int brick_count) {
	if (n < ROW) {
		return false;
	}
	const int instances = int(s[0]);
	const int models = int(s[1]);
	_cell = s[2];
	if (instances < 0 || models < 0 || !(_cell > 0.f) || ROW * (1 + models + instances) > n) {
		return false;
	}
	_models.resize(models);
	for (int m = 0; m < models; ++m) {
		const float *r = s + ROW * (1 + m);
		Model &md = _models[m];
		md.nx = int(r[0]);
		md.ny = int(r[1]);
		md.nz = int(r[2]);
		md.cell = r[3];
		md.band = r[4];
		md.ox = r[5];
		md.oy = r[6];
		md.oz = r[7];
		md.bx = int(r[8]);
		md.by = int(r[9]);
		md.bz = int(r[10]);
		md.table = int(r[11]);
		md.data = int(r[12]);
		const int64_t table_len = int64_t(md.bx) * md.by * md.bz;
		if (md.nx != md.bx * 8 || md.ny != md.by * 8 || md.nz != md.bz * 8 || !(md.cell > 0.f) || md.table < 0 ||
				md.table + table_len > n) {
			return false;
		}
		_max_band = md.band > _max_band ? md.band : _max_band;
	}
	_tables.resize(n);
	for (int i = 0; i < n; ++i) {
		_tables[i] = int32_t(s[i]);
	}
	for (const Model &md : _models) {
		const int64_t table_len = int64_t(md.bx) * md.by * md.bz;
		for (int64_t t = 0; t < table_len; ++t) {
			const int32_t v = _tables[md.table + t];
			if (v < -2 || (v >= 0 && md.data + v >= brick_count)) {
				return false;
			}
		}
	}
	_instances.resize(instances);
	for (int i = 0; i < instances; ++i) {
		const float *r = s + ROW * (1 + models + i);
		Instance &in = _instances[i];
		in.model = int(r[0]);
		if (in.model < 0 || in.model >= models) {
			return false;
		}
		in.px = r[1];
		in.py = r[2];
		in.pz = r[3];
		for (int k = 0; k < 9; ++k) {
			in.r[k] = r[4 + k];
		}
		in.reach = r[13];
		const int64_t x0 = int64_t(std::floor((in.px - in.reach) / _cell)), x1 = int64_t(std::floor((in.px + in.reach) / _cell));
		const int64_t y0 = int64_t(std::floor((in.py - in.reach) / _cell)), y1 = int64_t(std::floor((in.py + in.reach) / _cell));
		const int64_t z0 = int64_t(std::floor((in.pz - in.reach) / _cell)), z1 = int64_t(std::floor((in.pz + in.reach) / _cell));
		if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 4096) {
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
	_bricks.assign(bricks, bricks + int64_t(brick_count) * 512);
	return true;
}

float CarveFieldData::at(const Model &m, int i, int j, int k) const {
	const int32_t t = _tables[m.table + (i >> 3) + m.bx * ((j >> 3) + m.by * (k >> 3))];
	if (t == -1) {
		return m.band;
	}
	if (t == -2) {
		return -m.band;
	}
	return Math::half_to_float(_bricks[int64_t(m.data + t) * 512 + (i & 7) + 8 * ((j & 7) + 8 * (k & 7))]);
}

float CarveFieldData::sample(float x, float y, float z) const {
	if (_instances.empty()) {
		return NONE;
	}
	const float cx = x / _cell;
	const float cy = y / _cell;
	const float cz = z / _cell;
	auto it = _cells.find(pack(int64_t(std::floor(cx)), int64_t(std::floor(cy)), int64_t(std::floor(cz))));
	if (it == _cells.end()) {
		return NONE;
	}
	float best = NONE;
	for (const uint32_t idx : it->second) {
		const Instance &in = _instances[idx];
		const Model &m = _models[in.model];
		const float dx = x - in.px;
		const float dy = y - in.py;
		const float dz = z - in.pz;
		float q[3];
		for (int row = 0; row < 3; ++row) {
			float a = in.r[row * 3] * dx;
			const float b = in.r[row * 3 + 1] * dy;
			a = a + b;
			const float c = in.r[row * 3 + 2] * dz;
			a = a + c;
			q[row] = a;
		}
		float u = q[0] - m.ox;
		u = u / m.cell;
		u = u - 0.5f;
		float v = q[1] - m.oy;
		v = v / m.cell;
		v = v - 0.5f;
		float w = q[2] - m.oz;
		w = w / m.cell;
		w = w - 0.5f;
		if (!(u >= 0.f && v >= 0.f && w >= 0.f && u <= float(m.nx - 1) && v <= float(m.ny - 1) && w <= float(m.nz - 1))) {
			continue;
		}
		int i0 = int(std::floor(u));
		int j0 = int(std::floor(v));
		int k0 = int(std::floor(w));
		i0 = i0 > m.nx - 2 ? m.nx - 2 : i0;
		j0 = j0 > m.ny - 2 ? m.ny - 2 : j0;
		k0 = k0 > m.nz - 2 ? m.nz - 2 : k0;
		const float fu = u - float(i0);
		const float fv = v - float(j0);
		const float fw = w - float(k0);
		const float a000 = at(m, i0, j0, k0), a100 = at(m, i0 + 1, j0, k0);
		const float a010 = at(m, i0, j0 + 1, k0), a110 = at(m, i0 + 1, j0 + 1, k0);
		const float a001 = at(m, i0, j0, k0 + 1), a101 = at(m, i0 + 1, j0, k0 + 1);
		const float a011 = at(m, i0, j0 + 1, k0 + 1), a111 = at(m, i0 + 1, j0 + 1, k0 + 1);
		float t;
		t = a100 - a000;
		t = t * fu;
		const float c00 = a000 + t;
		t = a110 - a010;
		t = t * fu;
		const float c10 = a010 + t;
		t = a101 - a001;
		t = t * fu;
		const float c01 = a001 + t;
		t = a111 - a011;
		t = t * fu;
		const float c11 = a011 + t;
		t = c10 - c00;
		t = t * fv;
		const float c0 = c00 + t;
		t = c11 - c01;
		t = t * fv;
		const float c1 = c01 + t;
		t = c1 - c0;
		t = t * fw;
		const float d = c0 + t;
		const float term = -d;
		best = term > best ? term : best;
	}
	return best;
}

math::Interval CarveFieldData::range(math::Interval x, math::Interval y, math::Interval z) const {
	for (const Instance &in : _instances) {
		const float qx = in.px < x.min ? x.min - in.px : (in.px > x.max ? in.px - x.max : 0.f);
		const float qy = in.py < y.min ? y.min - in.py : (in.py > y.max ? in.py - y.max : 0.f);
		const float qz = in.pz < z.min ? z.min - in.pz : (in.pz > z.max ? in.pz - z.max : 0.f);
		if (qx * qx + qy * qy + qz * qz <= in.reach * in.reach) {
			return math::Interval(NONE, _max_band);
		}
	}
	return math::Interval(NONE, NONE);
}

} // namespace zylann::voxel
