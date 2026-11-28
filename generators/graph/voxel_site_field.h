#ifndef VOXEL_SITE_FIELD_H
#define VOXEL_SITE_FIELD_H

// Starfall: the sites on a body (docs/sites.md §5), read by the SiteField graph node. Each site is a footprint on the
// ground with a pad its area is flattened to. For a point, the node finds the site whose footprint (or skirt) holds
// it and returns one of: 0 the pad radius P, 1 the fill floor F, 2 the cut weight, 3 the fill weight (each weight
// is 1 inside the footprint, falling over the skirt with a smoothstep, times the site's cut or fill switch). The
// graph composes the flattened SDF from those with plain nodes. Outside every site all four are 0.
//
// The node's "sites" parameter is an RF Image, ROW floats wide: row 0 the header (count, cell size), then one row
// per site: dir x, y, z, pad P, floor F, radius, outer (radius + skirt), cut, fill, priority, top (the highest
// ground the site may cut, as a radius), 0. The data is built when the graph compiles and never changes after.
// The game's C# copy (World/Sites/SiteField.cs) repeats these float operations exactly.

#include "../../util/containers/std_unordered_map.h"
#include "../../util/containers/std_vector.h"
#include "../../util/math/interval.h"
#include <cstdint>

namespace zylann::voxel {

struct SiteFieldData {
	static const int ROW = 12;

	struct Site {
		float dx, dy, dz, pad, floor, radius, outer, cut, fill, priority, top;
	};

	// `rows` rows of ROW floats (the header first). Returns false if they are malformed.
	bool load(const float *rows, int row_count);
	float sample(float x, float y, float z, int output) const;
	math::Interval range(math::Interval x, math::Interval y, math::Interval z, int output) const;
	int site_count() const { return int(_sites.size()); }

private:
	int64_t cell_key(float nx, float ny, float nz) const;
	static int64_t pack(int64_t ix, int64_t iy, int64_t iz) {
		return ((ix & 0x1fffff) << 42) | ((iy & 0x1fffff) << 21) | (iz & 0x1fffff);
	}

	bool reaches(const Site &s, math::Interval x, math::Interval y, math::Interval z) const;

	StdVector<Site> _sites;
	StdUnorderedMap<int64_t, StdVector<uint32_t>> _cells;
	float _cell = 1.f;
	// range analysis: each site's reach (a sphere about its pad) in RANGE_CELL m cells of body-local space, so a
	// block looks at the few sites near it instead of all of them
	static constexpr float RANGE_CELL = 256.f;
	StdUnorderedMap<int64_t, StdVector<uint32_t>> _range_cells;
	StdVector<float> _reach;
};

} // namespace zylann::voxel

#endif // VOXEL_SITE_FIELD_H
