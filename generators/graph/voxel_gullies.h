#ifndef VOXEL_GULLIES_H
#define VOXEL_GULLIES_H

// Starfall: mountains with branching gullies for the Gullies graph node (docs/planet-height-tiles.md §4). Written from
// Rune Skovbo Johansen's description of the technique
// (https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html); none of the published code is used.
//
// A base noise raised to `amplitude` metres, then octaves of gullies, each a point query with no neighbours to simulate:
// - stripes across the downhill direction, one pivot per jittered 3D cell, blended as (cosine, sine) pairs and their
//   length brought back to 1 where the cells agree, so ridges stay crisp;
// - each octave fades toward the shape of the one before it where that one is flat (its ridges and creases), so a small
//   gully never cuts a big ridge, and toward the base's own peaks and valleys where the base is flat;
// - the slope the next octave follows takes each gully's side as straight, so branches leave at a clean angle.
//
// Only + - * /, sqrt and floor, and integer hashing: no transcendental functions, so the game's C# copy
// (World/Stack/Gullies.cs) gives the same floats bit for bit (the engine is built with -ffp-contract=off).

#include <cstdint>
#include <memory>
#include <vector>

namespace zylann::voxel {

// Trivial (graph node params are copied as raw bytes); the node's defaults are in nodes/noise.h.
struct GulliesSettings {
	float amplitude; // m: the base noise's height
	float step; // m: finite-difference step for the base noise's slope
	float depth; // m: the first octave's height, either way
	float size; // m: the first octave's cell
	float stripes; // gullies a cell
	int octaves;
	float gain; // each octave's depth over the one before
	float lacunarity; // each octave's frequency over the one before
	float slope; // the base's slope (m/m) where gullies are at full depth
	float follow; // the slope the first octave takes the base to have when it bends the next ones
	float detail; // 1-2: how far small gullies reach up the ridges of big ones
	float weight; // 0-1: the gullies' share of the depth, the rest sharpens the base's peaks and valleys
	float valley; // the base noise's value that is a valley floor
	float peak; // and a summit
	float round_ridges; // 0-1: how rounded ridges are, the same width at every octave
	float round_creases;
	int seed;
};

// The heights of `count` points, several worked out side by side (what a point gets does not depend on which).
// n0: the base noise there, the mean of it at the point and a step along each axis; gx, gy, gz: the raised base's slope (m/m)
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
);

// How many of the octaves are at least as wide as what this thread is asked for (GulliesFinest).
int gullies_octaves(const GulliesSettings &s);

// While it lives, the calling thread's gullies narrower than `finest` metres are left out (0: none are): a height tile
// whose points stand further apart would draw them as noise.
class GulliesFinest {
public:
	explicit GulliesFinest(float finest);
	~GulliesFinest();
	GulliesFinest(const GulliesFinest &) = delete;
	GulliesFinest &operator=(const GulliesFinest &) = delete;

private:
	float _before;
};

// What narrows this thread's look (GulliesFinest), in metres; 0: nothing does.
float gullies_finest();

// This thread is making a height tile (a GulliesFinest lives).
bool gullies_in_tile();

// While it lives, the box of space the calling thread's range analysis is of. The intervals a node is given have lost how
// x, y and z go together, and a box brought onto a sphere by them is half as wide again as it is.
class GulliesBox {
public:
	GulliesBox(double x0, double y0, double z0, double x1, double y1, double z1);
	~GulliesBox();
	GulliesBox(const GulliesBox &) = delete;
	GulliesBox &operator=(const GulliesBox &) = delete;

	// the least corner and the greatest, or null
	static const double *now();

private:
	double _box[6];
	const double *_before;
};

// While it lives, the calling thread's Gullies nodes on a sphere (their `radius`) give heights read between the points of
// a grid laid on the sphere over a box, `spacing` metres apart, each worked out once: enough to tell which voxels are far
// from the ground, for as many voxels as lie over one another.
class GulliesRough {
public:
	struct Grid {
		uint32_t serial; // whose (a compiled node's)
		int up; // the axis nearest to up, worked out from the other two
		double sign;
		int32_t i0, j0;
		int ni, nj;
		std::vector<float> height; // NaN: not worked out yet
	};

	// x0..z1: the box, whose corners bound it on the sphere only where it is small for its way from the middle: `fits`
	GulliesRough(double x0, double y0, double z0, double x1, double y1, double z1, double spacing);
	~GulliesRough();
	GulliesRough(const GulliesRough &) = delete;
	GulliesRough &operator=(const GulliesRough &) = delete;

	static bool fits(double x0, double y0, double z0, double x1, double y1, double z1);

	// the one that lives on this thread, or null
	static GulliesRough *now();
	double spacing() const {
		return _spacing;
	}
	// a node's grid on its sphere; null: none can be laid
	Grid *of(uint32_t serial, double radius);

private:
	double _box[6];
	double _spacing;
	GulliesRough *_before;
};

// While it lives, the calling thread's Gullies nodes keep what they gave for each of up to `capacity` numbered points,
// and give it again where a point is read at the same place: a solve looks at a point several times on its way down one
// direction, and the mountains there depend on the direction alone.
class GulliesKept {
public:
	// one node's: where each point was read, and what it gave
	struct Node {
		const void *noise;
		GulliesSettings settings;
		std::vector<float> x, y, z, height;
	};

	explicit GulliesKept(unsigned int capacity);
	~GulliesKept();
	GulliesKept(const GulliesKept &) = delete;
	GulliesKept &operator=(const GulliesKept &) = delete;

	// other points from now on
	void clear();
	// the numbers of the points the next look reads, in its order (kept by the caller while it does)
	void look(const uint32_t *ids, unsigned int count);

	// what this thread keeps for a node in a look of `count` points, and their numbers; null: nothing is kept
	static Node *of(const void *noise, const GulliesSettings &settings, unsigned int count, const uint32_t *&ids);
};

} // namespace zylann::voxel

#endif // VOXEL_GULLIES_H
