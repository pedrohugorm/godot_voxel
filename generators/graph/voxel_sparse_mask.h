#ifndef VOXEL_SPARSE_MASK_H
#define VOXEL_SPARSE_MASK_H

// Starfall: a painted mask on a body, as sparse tiles on a cube-sphere, read by the SparseMask graph node.
// The six cube faces (OpenGL cubemap convention, by direction from the body's centre) are each a quadtree: level L
// splits a face into 2^L x 2^L tiles of TILE x TILE 8-bit texels. Sampling a direction reads the finest tile that
// exists there, bilinear within the tile (texels clamped at its edges).
// The node's "tiles" parameter is an L8 Image with one row per tile (ENTRY bytes wide): u8 face, u8 level,
// int32 x, int32 y (little endian), then TILE*TILE texels. The mask is built when the graph compiles and never
// changes after.
// The game's C# copy (World/Stack/SparseMask.cs) repeats these float operations exactly.

#include "../../util/containers/std_unordered_map.h"
#include "../../util/containers/std_vector.h"
#include <cstdint>

namespace zylann::voxel {

struct SparseMaskData {
	static const int TILE = 64;
	static const int MAX_LEVEL = 15;
	static const int COVER_LEVEL = 5; // 32 x 32 cells per face: "anything painted under here?"
	static const int ENTRY = 2 + 4 + 4 + TILE * TILE;

	// `count` rows of ENTRY bytes. Returns false if they are malformed.
	bool load(const uint8_t *bytes, int count);
	float sample(float x, float y, float z) const;
	int tile_count() const { return int(_tiles.size()); }

private:
	static uint64_t key(int face, int level, int x, int y) {
		return (uint64_t(face) << 56) | (uint64_t(level) << 48) | (uint64_t(x) << 24) | uint64_t(y);
	}
	void mark(int face, int level, int x, int y);

	StdUnorderedMap<uint64_t, uint32_t> _tiles; // key -> offset into _texels
	StdVector<uint8_t> _texels;
	bool _has_level[MAX_LEVEL + 1] = {};
	bool _cover[6][1 << COVER_LEVEL][1 << COVER_LEVEL] = {};
};

} // namespace zylann::voxel

#endif // VOXEL_SPARSE_MASK_H
