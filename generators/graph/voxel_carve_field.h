#ifndef VOXEL_CARVE_FIELD_H
#define VOXEL_CARVE_FIELD_H

// Starfall: the structures carved into a body's ground (docs/sites.md §5, "Carve"), read by the CarveField graph node.
// Each carving structure is an instance of a model's envelope grid: a sparse signed-distance grid (negative inside
// the envelope), placed by an origin and a rotation. The node returns, at a point, the largest of −distance over the
// instances that hold it, or NONE outside every one; the graph takes max(S, that), so the ground inside an envelope
// becomes air.
//
// Parameters:
//   index  — an RF Image, 16 floats a row, read as one stream: a header (instance count, model count, hash cell,
//            NONE), 16 floats per model (nx, ny, nz, cell, band, origin x, y, z, bricks x, y, z, table offset into
//            the stream, data offset in bricks), 16 per instance (model, position x, y, z, the 3 × 3 rotation from
//            body-local to model space by rows, reach), then each model's brick table (an offset in bricks, or −1
//            all outside, −2 all inside).
//   bricks — an RH Image, one 8 × 8 × 8 brick of half floats a row.
// Built when the graph compiles and never changed after. The game's C# copy (World/Sites/CarveField.cs) repeats
// these float operations exactly.

#include "../../util/containers/std_unordered_map.h"
#include "../../util/containers/std_vector.h"
#include "../../util/math/interval.h"
#include <cstdint>

namespace zylann::voxel {

struct CarveFieldData {
	static const int ROW = 16;
	static constexpr float NONE = -10000.f;

	struct Model {
		int nx, ny, nz, bx, by, bz, table, data;
		float cell, band, ox, oy, oz;
	};
	struct Instance {
		int model;
		float px, py, pz;
		float r[9];
		float reach;
	};

	bool load(const float *index, int index_floats, const uint16_t *bricks, int brick_count);
	float sample(float x, float y, float z) const;
	math::Interval range(math::Interval x, math::Interval y, math::Interval z) const;

private:
	float at(const Model &m, int i, int j, int k) const;
	static int64_t pack(int64_t ix, int64_t iy, int64_t iz) {
		return ((ix & 0x1fffff) << 42) | ((iy & 0x1fffff) << 21) | (iz & 0x1fffff);
	}

	StdVector<Model> _models;
	StdVector<Instance> _instances;
	StdVector<int32_t> _tables;
	StdVector<uint16_t> _bricks; // half floats, decoded per read (exact either way; half the memory)
	StdUnorderedMap<int64_t, StdVector<uint32_t>> _cells;
	float _cell = 64.f;
	float _max_band = 0.f;
};

} // namespace zylann::voxel

#endif // VOXEL_CARVE_FIELD_H
