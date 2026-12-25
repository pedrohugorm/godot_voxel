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

// n0: the base noise there, the mean of it at the point and a step along each axis; gx, gy, gz: the raised base's slope (m/m)
float gullies_height(const GulliesSettings &s, float x, float y, float z, float n0, float gx, float gy, float gz);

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

} // namespace zylann::voxel

#endif // VOXEL_GULLIES_H
