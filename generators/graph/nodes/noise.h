#include "../../../util/godot/classes/fast_noise_lite.h"
#include "../../../util/noise/fast_noise_lite/fast_noise_lite.h"
#include "../../../util/noise/fast_noise_lite/fast_noise_lite_range.h"
#include "../../../util/noise/gd_noise_range.h"
#include "../../../util/noise/spot_noise.h"
#include "../../../util/profiling.h"
#include "../node_type_db.h"
#include "../voxel_erosion.h"
#include "../voxel_gullies.h"
#include <atomic>

#ifdef VOXEL_ENABLE_FAST_NOISE_2
#include "../../../util/noise/fast_noise_2.h"
#endif

#ifdef VOXEL_ENABLE_GPU
#include "../../../shaders/fast_noise_lite_shader.h"
#endif

namespace zylann::voxel::pg {

template <typename T>
Variant create_resource_to_variant() {
	Ref<T> res;
	res.instantiate();
	return Variant(res);
}

// Starfall: a Gullies node's base noise with only the octaves as wide as what this thread is asked for (GulliesFinest),
// one at least. False where it has them all. What `out` gives times `share` is the noise less the octaves left out.
inline bool gullies_base(const ZN_FastNoiseLite &noise, ::fast_noise_lite::FastNoiseLite &out, float &share) {
	const ZN_FastNoiseLite::FractalType fractal = noise.get_fractal_type();
	if (gullies_finest() <= noise.get_period() * 0.001f || noise.get_warp_noise().is_valid() ||
		noise.get_fractal_weighted_strength() != 0.f ||
		(fractal != ZN_FastNoiseLite::FRACTAL_FBM && fractal != ZN_FastNoiseLite::FRACTAL_RIDGED)) {
		return false;
	}
	const int octaves = noise.get_fractal_octaves();
	const float gain = std::abs(noise.get_fractal_gain());
	float width = noise.get_period();
	float amp = 1.f;
	float kept = 0.f;
	float all = 0.f;
	int n = 0;
	for (int o = 0; o < octaves; ++o) {
		all += amp;
		if (o == n && (o == 0 || width >= gullies_finest())) {
			kept += amp;
			++n;
		}
		amp *= gain;
		width /= noise.get_fractal_lacunarity();
	}
	if (n >= octaves) {
		return false;
	}
	out = noise.get_noise_internal();
	out.SetFractalOctaves(n);
	// each scales its octaves to add up to 1
	share = kept / all;
	return true;
}

// Starfall: the Gullies node at `count` points, `read` giving its base noise.
template <typename Read_F>
inline void gullies_at(
		const Read_F &read,
		const GulliesSettings &s,
		unsigned int count,
		const float *x,
		const float *y,
		const float *z,
		float *out
) {
	const float k = s.amplitude / s.step;
	constexpr unsigned int chunk = 256;
	float mean[chunk], gx[chunk], gy[chunk], gz[chunk];
	for (unsigned int from = 0; from < count; from += chunk) {
		const unsigned int n = math::min(count - from, chunk);
		for (unsigned int i = 0; i < n; ++i) {
			const float px = x[from + i];
			const float py = y[from + i];
			const float pz = z[from + i];
			const float n0 = read(px, py, pz);
			// the base's slope (m/m), by forward differences
			const float nx = read(px + s.step, py, pz);
			const float ny = read(px, py + s.step, pz);
			const float nz = read(px, py, pz + s.step);
			gx[i] = (nx - n0) * k;
			gy[i] = (ny - n0) * k;
			gz[i] = (nz - n0) * k;
			// the base is the mean of the four: a ridged noise's crest is a crease as sharp as a knife, which no mesh
			// draws without teeth, and its two sides are planes; this turns it over `step` metres instead
			mean[i] = (n0 + nx + ny + nz) * 0.25f;
		}
		gullies_heights(s, n, x + from, y + from, z + from, mean, gx, gy, gz, out + from);
	}
}

// Starfall: what a Gullies node read on the sphere of `radius` gives, between the points of a grid on it (GulliesRough).
template <typename Read_F>
inline void gullies_rough(
		const Read_F &read,
		const GulliesSettings &s,
		double radius,
		double spacing,
		GulliesRough::Grid &grid,
		unsigned int count,
		const float *const *at,
		float *out
) {
	const int u = (grid.up + 1) % 3;
	const int v = (grid.up + 2) % 3;
	const double inv = 1.0 / spacing;
	static thread_local StdVector<uint32_t> cells;
	static thread_local StdVector<uint32_t> missing;
	static thread_local StdVector<float> points;
	cells.resize(count);
	missing.clear();
	for (unsigned int k = 0; k < count; ++k) {
		const int i = math::clamp(int(std::floor(double(at[u][k]) * inv)) - grid.i0, 0, grid.ni - 2);
		const int j = math::clamp(int(std::floor(double(at[v][k]) * inv)) - grid.j0, 0, grid.nj - 2);
		const uint32_t cell = i + j * grid.ni;
		cells[k] = cell;
		for (const uint32_t p : { cell, cell + 1, cell + grid.ni, cell + grid.ni + 1 }) {
			if (std::isnan(grid.height[p])) {
				grid.height[p] = 0.f; // asked for once
				missing.push_back(p);
			}
		}
	}
	if (missing.size() > 0) {
		const unsigned int n = missing.size();
		points.resize(n * 4);
		float *p[3] = { points.data(), points.data() + n, points.data() + 2 * n };
		float *heights = points.data() + 3 * n;
		for (unsigned int k = 0; k < n; ++k) {
			const double a = (grid.i0 + int(missing[k] % grid.ni)) * spacing;
			const double b = (grid.j0 + int(missing[k] / grid.ni)) * spacing;
			p[u][k] = a;
			p[v][k] = b;
			p[grid.up][k] = grid.sign * std::sqrt(math::max(radius * radius - a * a - b * b, 0.0));
		}
		gullies_at(read, s, n, p[0], p[1], p[2], heights);
		for (unsigned int k = 0; k < n; ++k) {
			grid.height[missing[k]] = heights[k];
		}
	}
	for (unsigned int k = 0; k < count; ++k) {
		const uint32_t cell = cells[k];
		const float fi = double(at[u][k]) * inv - (grid.i0 + int(cell % grid.ni));
		const float fj = double(at[v][k]) * inv - (grid.j0 + int(cell / grid.ni));
		const float *h = grid.height.data() + cell;
		const float a = h[0] + (h[1] - h[0]) * fi;
		const float b = h[grid.ni] + (h[grid.ni + 1] - h[grid.ni]) * fi;
		out[k] = a + (b - a) * fj;
	}
}

// Starfall: what a Gullies node read on the sphere of `radius` gives in a box, told from a grid of points of the sphere's
// patch there: the least and the most of them, out by the most two neighbours differ and by the octaves too narrow for
// the grid. Without it a block of voxels hundreds of metres over the mountains or under them has every voxel worked out,
// as the node's full range is hundreds of metres. False where the grid is too coarse to say.
inline bool gullies_range_on_sphere(
		const ZN_FastNoiseLite &noise,
		const GulliesSettings &s,
		float radius,
		uint32_t serial,
		const math::Interval &x,
		const math::Interval &y,
		const math::Interval &z,
		math::Interval &out
) {
	// The grid is the planet's, not the box's: the blocks over and beside this one read the same points, kept here (by
	// thread; one that falls on another's place takes it).
	struct Kept {
		uint32_t serial = 0; // 0: none
		int8_t axis = 0;
		int8_t doubled = 0;
		int32_t i = 0;
		int32_t j = 0;
		float height = 0.f;
	};
	const uint32_t places = 1 << 15;
	static thread_local StdVector<Kept> kept;
	if (kept.size() == 0) {
		kept.resize(places);
	}
	const int cells = 16;
	const int most = cells + 2;
	math::Interval in[3] = { x, y, z };
	const double *box = GulliesBox::now();
	if (box != nullptr) {
		// the box's own corners, brought onto the sphere: they bound it only where it is small for its way from the middle
		double away = 0.0;
		double across = 0.0;
		for (int a = 0; a < 3; ++a) {
			away += 0.25 * (box[a] + box[a + 3]) * (box[a] + box[a + 3]);
			across += (box[a + 3] - box[a]) * (box[a + 3] - box[a]);
		}
		if (away < 400.0 * across) {
			return false;
		}
		math::Interval on[3];
		for (int c = 0; c < 8; ++c) {
			const double q[3] = { box[(c & 1) * 3], box[((c >> 1) & 1) * 3 + 1], box[((c >> 2) & 1) * 3 + 2] };
			const double k = double(radius) / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
			for (int a = 0; a < 3; ++a) {
				if (c == 0) {
					on[a] = math::Interval::from_single_value(q[a] * k);
				} else {
					on[a].add_point(q[a] * k);
				}
			}
		}
		for (int a = 0; a < 3; ++a) {
			// what floats and the sphere's curve leave uncertain
			in[a] = math::Interval(math::max(in[a].min, on[a].min - 0.25), math::min(in[a].max, on[a].max + 0.25));
			if (in[a].min > in[a].max) {
				return false;
			}
		}
	}
	double mid[3];
	double side = 0.0;
	for (int a = 0; a < 3; ++a) {
		mid[a] = 0.5 * (double(in[a].min) + double(in[a].max));
		side = math::max(side, double(in[a].max) - double(in[a].min));
	}
	// the axis nearest to up is worked out from the other two
	int up = 0;
	for (int a = 1; a < 3; ++a) {
		if (std::abs(mid[a]) > std::abs(mid[up])) {
			up = a;
		}
	}
	const int u = (up + 1) % 3;
	const int v = (up + 2) % 3;
	double grid = 2.0;
	int doubled = 0;
	while (side > grid * cells) {
		if (++doubled > 6) {
			return false;
		}
		grid *= 2.0;
	}
	const int32_t i0 = int32_t(std::floor(double(in[u].min) / grid));
	const int32_t j0 = int32_t(std::floor(double(in[v].min) / grid));
	const int ni = math::min(int32_t(std::ceil(double(in[u].max) / grid)) - i0 + 1, most);
	const int nj = math::min(int32_t(std::ceil(double(in[v].max) / grid)) - j0 + 1, most);
	// along the ground a cell is up to 1.7 times as long as across the axis
	const float cell = 1.75 * grid;

	// the base's narrowest octave has to be seen by the grid
	float period = noise.get_period();
	if (noise.get_fractal_type() != ZN_FastNoiseLite::FRACTAL_NONE) {
		for (int o = 1; o < noise.get_fractal_octaves(); ++o) {
			period /= noise.get_fractal_lacunarity();
		}
	}
	if (cell * 4.f > period) {
		return false;
	}
	// a gully octave narrower than that is taken at its full depth
	float unseen = 0.f;
	float amp = s.depth;
	float width = s.size / s.stripes;
	for (int o = 0; o < s.octaves; ++o) {
		if (width < cell * 3.f) {
			unseen += std::abs(amp);
		}
		amp *= s.gain;
		width /= s.lacunarity;
	}

	const auto read = [&noise](float px, float py, float pz) { return noise.get_noise_3d(px, py, pz); };
	float heights[most * most];
	bool has[most * most] = {};
	// the points not kept: worked out together, after
	float asked[3][most * most];
	Kept *asked_place[most * most];
	uint16_t asked_index[most * most];
	unsigned int asked_count = 0;
	bool any = false;
	float low = 0.f;
	float high = 0.f;
	float jump = 0.f;
	const double r2 = double(radius) * double(radius);
	const int8_t axis = mid[up] < 0.0 ? -1 - up : 1 + up;
	for (int j = 0; j < nj; ++j) {
		for (int i = 0; i < ni; ++i) {
			double p[3];
			p[u] = grid * (i0 + i);
			p[v] = grid * (j0 + j);
			const double h2 = r2 - p[u] * p[u] - p[v] * p[v];
			if (h2 <= 0.0) {
				continue;
			}
			p[up] = mid[up] < 0.0 ? -std::sqrt(h2) : std::sqrt(h2);
			// off the box by more than a cell: not of this patch
			if (p[up] < double(in[up].min) - 2.0 * cell || p[up] > double(in[up].max) + 2.0 * cell) {
				continue;
			}
			if (box != nullptr) {
				// the way up through this point goes by the box a cell off or more: nothing of the box is over it
				double in_from = 0.0;
				double in_to = 1.0e30;
				for (int a = 0; a < 3; ++a) {
					const double lo = box[a] - cell;
					const double hi = box[a + 3] + cell;
					if (std::abs(p[a]) < 1.0) {
						if (lo > 0.0 || hi < 0.0) {
							in_to = -1.0;
						}
						continue;
					}
					const double ta = lo / p[a];
					const double tb = hi / p[a];
					in_from = math::max(in_from, math::min(ta, tb));
					in_to = math::min(in_to, math::max(ta, tb));
				}
				if (in_from > in_to) {
					continue;
				}
			}
			const uint32_t place = (uint32_t(i0 + i) + uint32_t(j0 + j) * 181u + serial * 7919u) & (places - 1);
			Kept &k = kept[place];
			if (k.serial != serial || k.axis != axis || k.doubled != doubled || k.i != i0 + i || k.j != j0 + j) {
				k = Kept{ serial,
						  axis,
						  int8_t(doubled),
						  i0 + i,
						  j0 + j,
						  0.f };
				asked[0][asked_count] = p[0];
				asked[1][asked_count] = p[1];
				asked[2][asked_count] = p[2];
				asked_place[asked_count] = &k;
				asked_index[asked_count] = i + j * most;
				++asked_count;
			}
			heights[i + j * most] = k.height;
			has[i + j * most] = true;
		}
	}
	if (asked_count > 0) {
		float found[most * most];
		gullies_at(read, s, asked_count, asked[0], asked[1], asked[2], found);
		for (unsigned int k = 0; k < asked_count; ++k) {
			asked_place[k]->height = found[k];
			heights[asked_index[k]] = found[k];
		}
	}
	for (int j = 0; j < nj; ++j) {
		for (int i = 0; i < ni; ++i) {
			const int at = i + j * most;
			if (!has[at]) {
				continue;
			}
			const float h = heights[at];
			low = any ? math::min(low, h) : h;
			high = any ? math::max(high, h) : h;
			any = true;
			if (i > 0 && has[at - 1]) {
				jump = math::max(jump, std::abs(h - heights[at - 1]));
			}
			if (j > 0 && has[at - most]) {
				jump = math::max(jump, std::abs(h - heights[at - most]));
			}
		}
	}
	if (!any) {
		return false;
	}
	const float margin = 1.25f * jump + unseen + 1.f;
	out = math::Interval(low - margin, high + margin);
	return true;
}

#ifdef VOXEL_ENABLE_GPU

int godot_domain_warp_to_fnl(FastNoiseLite::DomainWarpFractalType gd_domain_warp_type) {
	switch (gd_domain_warp_type) {
		case FastNoiseLite::DOMAIN_WARP_FRACTAL_NONE:
			return ::fast_noise_lite::FastNoiseLite::FractalType_None;
		case FastNoiseLite::DOMAIN_WARP_FRACTAL_PROGRESSIVE:
			return ::fast_noise_lite::FastNoiseLite::FractalType_DomainWarpProgressive;
		case FastNoiseLite::DOMAIN_WARP_FRACTAL_INDEPENDENT:
			return ::fast_noise_lite::FastNoiseLite::FractalType_DomainWarpIndependent;
		default:
			return ::fast_noise_lite::FastNoiseLite::FractalType_None;
	}
}

void add_fast_noise_lite_state_config(ShaderGenContext &ctx, const FastNoiseLite &fnl) {
	// TODO Add missing options
	ctx.add_format(
			"fnl_state state = fnlCreateState({});\n"
			"state.noise_type = {};\n"
			"state.fractal_type = {};\n"
			"state.octaves = {};\n"
			"state.gain = {};\n"
			"state.frequency = {};\n"
			"state.lacunarity = {};\n"
			"state.cellular_distance_func = {};\n"
			"state.cellular_return_type = {};\n"
			"state.cellular_jitter_mod = {};\n",
			fnl.get_seed(),
			fnl.get_noise_type(),
			fnl.get_fractal_type(),
			fnl.get_fractal_octaves(),
			fnl.get_fractal_gain(),
			fnl.get_frequency(),
			fnl.get_fractal_lacunarity(),
			fnl.get_cellular_distance_function(),
			fnl.get_cellular_return_type(),
			fnl.get_cellular_jitter()
	);
	if (fnl.is_domain_warp_enabled()) {
		ctx.add_format(
				"fnl_state warp_state = fnlCreateState({});\n"
				"warp_state.domain_warp_type = {};\n"
				"warp_state.domain_warp_amp = {};\n"
				"warp_state.fractal_type = {};\n"
				"warp_state.octaves = {};\n"
				"warp_state.gain = {};\n"
				"warp_state.frequency = {};\n"
				"warp_state.lacunarity = {};\n",
				fnl.get_seed(),
				fnl.get_noise_type(),
				fnl.get_domain_warp_amplitude(),
				godot_domain_warp_to_fnl(fnl.get_domain_warp_fractal_type()),
				fnl.get_fractal_octaves(),
				fnl.get_fractal_gain(),
				fnl.get_domain_warp_frequency(),
				fnl.get_domain_warp_fractal_lacunarity()
		);
	}
}

void add_fast_noise_lite_gradient_state_config(ShaderGenContext &ctx, const ZN_FastNoiseLiteGradient &fnl) {
	ctx.add_format(
			"fnl_state warp_state = fnlCreateState({});\n"
			"warp_state.domain_warp_type = {};\n"
			"warp_state.domain_warp_amp = {};\n"
			"warp_state.fractal_type = {};\n"
			"warp_state.octaves = {};\n"
			"warp_state.gain = {};\n"
			"warp_state.frequency = {};\n"
			"warp_state.lacunarity = {};\n",
			fnl.get_seed(),
			fnl.get_noise_type(),
			fnl.get_amplitude(),
			fnl.get_fractal_type_fnl(),
			fnl.get_fractal_octaves(),
			fnl.get_fractal_gain(),
			1.0 / fnl.get_period(),
			fnl.get_fractal_lacunarity()
	);
}

void add_fast_noise_lite_state_config(ShaderGenContext &ctx, const ZN_FastNoiseLite &fnl) {
	// TODO Add missing options
	ctx.add_format(
			"fnl_state state = fnlCreateState({});\n"
			"state.noise_type = {};\n"
			"state.fractal_type = {};\n"
			"state.octaves = {};\n"
			"state.gain = {};\n"
			"state.frequency = {};\n"
			"state.lacunarity = {};\n"
			"state.cellular_distance_func = {};\n"
			"state.cellular_return_type = {};\n"
			"state.cellular_jitter_mod = {};\n",
			fnl.get_seed(),
			fnl.get_noise_type(),
			fnl.get_fractal_type(),
			fnl.get_fractal_octaves(),
			fnl.get_fractal_gain(),
			1.0 / fnl.get_period(),
			fnl.get_fractal_lacunarity(),
			fnl.get_cellular_distance_function(),
			fnl.get_cellular_return_type(),
			fnl.get_cellular_jitter()
	);
	Ref<ZN_FastNoiseLiteGradient> fnlg = fnl.get_warp_noise();
	if (fnlg.is_valid()) {
		add_fast_noise_lite_gradient_state_config(ctx, **fnlg);
	}
}

#endif

void register_noise_nodes(Span<NodeType> types) {
	using namespace math;

	{
		struct Params {
			// TODO Cannot be `const` because of an oversight in Godot, but the devs are not sure to do it
			// TODO We therefore have no guarantee it is thread-safe to use...
			Noise *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_NOISE_2D];
		t.name = "Noise2D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", Noise::get_class_static(), &create_resource_to_variant<FastNoiseLite>)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<Noise> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Noise::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_NOISE_2D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.noise->get_noise_2d(x.data[i], y.data[i]);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			ctx.set_output(0, get_range_2d(*p.noise, x, y));
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<Noise> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Noise::get_class_static())));
				return;
			}
			Ref<FastNoiseLite> fnl = noise;
			if (fnl.is_null()) {
				ctx.make_error(String(ZN_TTR("Shader generation with {0} is not supported."))
									   .format(varray(noise->get_class())));
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_state_config(ctx, **fnl);
			if (fnl->is_domain_warp_enabled()) {
				ctx.add_format(
						"float wx = {};\n"
						"float wy = {};\n"
						"fnlDomainWarp2D(warp_state, wx, wy);\n",
						"{} = fnlGetNoise2D(state, wx, wy);\n",
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_output_name(0)
				);
			} else {
				ctx.add_format(
						"{} = fnlGetNoise2D(state, {}, {});\n",
						ctx.get_output_name(0),
						ctx.get_input_name(0),
						ctx.get_input_name(1)
				);
			}
		};
#endif
	}
	{
		struct Params {
			// TODO Cannot be `const` because of an oversight in Godot, but the devs are not sure to do it
			// TODO We therefore have no guarantee it is thread-safe to use...
			Noise *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_NOISE_3D];
		t.name = "Noise3D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", Noise::get_class_static(), &create_resource_to_variant<FastNoiseLite>)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<Noise> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Noise::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_NOISE_3D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.noise->get_noise_3d(x.data[i], y.data[i], z.data[i]);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			ctx.set_output(0, get_range_3d(*p.noise, x, y, z));
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<Noise> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(Noise::get_class_static())));
				return;
			}
			Ref<FastNoiseLite> fnl = noise;
			if (fnl.is_null()) {
				ctx.make_error(String(ZN_TTR("Shader generation with {0} is not supported."))
									   .format(varray(noise->get_class())));
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_state_config(ctx, **fnl);
			if (fnl->is_domain_warp_enabled()) {
				ctx.add_format(
						"float wx = {};\n"
						"float wy = {};\n"
						"float wz = {};\n"
						"fnlDomainWarp3D(warp_state, wx, wy, wz);\n"
						"{} = fnlGetNoise3D(state, wx, wy, wz);\n",
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_input_name(2),
						ctx.get_output_name(0)
				);
			} else {
				ctx.add_format(
						"{} = fnlGetNoise3D(state, {}, {}, {});\n",
						ctx.get_output_name(0),
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_input_name(2)
				);
			}
		};
#endif
	}
	{
		struct Params {
			const ZN_FastNoiseLite *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_2D];
		t.name = "FastNoise2D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param(
						"noise", ZN_FastNoiseLite::get_class_static(), &create_resource_to_variant<ZN_FastNoiseLite>
				)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_2D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.noise->get_noise_2d(x.data[i], y.data[i]);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			ctx.set_output(0, get_fnl_range_2d(*p.noise, x, y));
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_state_config(ctx, **noise);

			if (noise->get_warp_noise().is_valid()) {
				ctx.add_format(
						"float wx = {};\n"
						"float wy = {};\n"
						"fnlDomainWarp2D(warp_state, wx, wy);\n",
						"{} = fnlGetNoise2D(state, wx, wy);\n",
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_output_name(0)
				);
			} else {
				ctx.add_format(
						"{} = fnlGetNoise2D(state, {}, {});\n",
						ctx.get_output_name(0),
						ctx.get_input_name(0),
						ctx.get_input_name(1)
				);
			}
		};
#endif
	}
	{
		struct Params {
			const ZN_FastNoiseLite *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_3D];
		t.name = "FastNoise3D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param(
						"noise", ZN_FastNoiseLite::get_class_static(), &create_resource_to_variant<ZN_FastNoiseLite>
				)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_3D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = p.noise->get_noise_3d(x.data[i], y.data[i], z.data[i]);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			ctx.set_output(0, get_fnl_range_3d(*p.noise, x, y, z));
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_state_config(ctx, **noise);

			if (noise->get_warp_noise().is_valid()) {
				ctx.add_format(
						"float wx = {};\n"
						"float wy = {};\n"
						"float wz = {};\n"
						"fnlDomainWarp3D(warp_state, wx, wy, wz);\n"
						"{} = fnlGetNoise3D(state, wx, wy, wz);\n",
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_input_name(2),
						ctx.get_output_name(0)
				);
			} else {
				ctx.add_format(
						"{} = fnlGetNoise3D(state, {}, {}, {});\n",
						ctx.get_output_name(0),
						ctx.get_input_name(0),
						ctx.get_input_name(1),
						ctx.get_input_name(2)
				);
			}
		};
#endif
	}
	{
		struct Params {
			const ZN_FastNoiseLiteGradient *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_GRADIENT_2D];
		t.name = "FastNoiseGradient2D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out_x"));
		t.outputs.push_back(NodeType::Port("out_y"));
		t.params.push_back(
				NodeType::Param(
						"noise",
						ZN_FastNoiseLiteGradient::get_class_static(),
						&create_resource_to_variant<ZN_FastNoiseLiteGradient>
				)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLiteGradient> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null"))
									   .format(varray(ZN_FastNoiseLiteGradient::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_GRADIENT_2D");
			const Runtime::Buffer &xb = ctx.get_input(0);
			const Runtime::Buffer &yb = ctx.get_input(1);
			Runtime::Buffer &out_x = ctx.get_output(0);
			Runtime::Buffer &out_y = ctx.get_output(1);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out_x.size; ++i) {
				real_t x = xb.data[i];
				real_t y = yb.data[i];
				p.noise->warp_2d(x, y);
				out_x.data[i] = x;
				out_y.data[i] = y;
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			const math::Interval2 r = get_fnl_gradient_range_2d(*p.noise, x, y);
			ctx.set_output(0, r.x);
			ctx.set_output(1, r.y);
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<ZN_FastNoiseLiteGradient> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null"))
									   .format(varray(ZN_FastNoiseLiteGradient::get_class_static())));
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_gradient_state_config(ctx, **noise);
			ctx.add_format(
					"float wx = {};\n"
					"float wy = {};\n"
					"fnlDomainWarp2D(warp_state, wx, wy);\n"
					"{} = wx;\n"
					"{} = wy;\n",
					ctx.get_input_name(0),
					ctx.get_input_name(1),
					ctx.get_output_name(0),
					ctx.get_output_name(1)
			);
		};
#endif
	}
	{
		struct Params {
			const ZN_FastNoiseLiteGradient *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_GRADIENT_3D];
		t.name = "FastNoiseGradient3D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out_x"));
		t.outputs.push_back(NodeType::Port("out_y"));
		t.outputs.push_back(NodeType::Port("out_z"));
		t.params.push_back(
				NodeType::Param(
						"noise",
						ZN_FastNoiseLiteGradient::get_class_static(),
						&create_resource_to_variant<ZN_FastNoiseLiteGradient>
				)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLiteGradient> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null"))
									   .format(varray(ZN_FastNoiseLiteGradient::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_GRADIENT_3D");
			const Runtime::Buffer &xb = ctx.get_input(0);
			const Runtime::Buffer &yb = ctx.get_input(1);
			const Runtime::Buffer &zb = ctx.get_input(2);
			Runtime::Buffer &out_x = ctx.get_output(0);
			Runtime::Buffer &out_y = ctx.get_output(1);
			Runtime::Buffer &out_z = ctx.get_output(2);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out_x.size; ++i) {
				real_t x = xb.data[i];
				real_t y = yb.data[i];
				real_t z = zb.data[i];
				p.noise->warp_3d(x, y, z);
				out_x.data[i] = x;
				out_y.data[i] = y;
				out_z.data[i] = z;
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			// Shouldn't be null, it is checked when the graph is compiled
			const math::Interval3 r = get_fnl_gradient_range_3d(*p.noise, x, y, z);
			ctx.set_output(0, r.x);
			ctx.set_output(1, r.y);
			ctx.set_output(2, r.z);
		};

#ifdef VOXEL_ENABLE_GPU
		t.shader_gen_func = [](ShaderGenContext &ctx) {
			Ref<ZN_FastNoiseLiteGradient> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null"))
									   .format(varray(ZN_FastNoiseLiteGradient::get_class_static())));
				return;
			}
			ctx.require_lib_code("vg_fnl", g_fast_noise_lite_shader);
			add_fast_noise_lite_gradient_state_config(ctx, **noise);
			ctx.add_format(
					"float wx = {};\n"
					"float wy = {};\n"
					"float wz = {};\n"
					"fnlDomainWarp3D(warp_state, wx, wy, wz);\n"
					"{} = wx;\n"
					"{} = wy;\n"
					"{} = wz;\n",
					ctx.get_input_name(0),
					ctx.get_input_name(1),
					ctx.get_input_name(2),
					ctx.get_output_name(0),
					ctx.get_output_name(1),
					ctx.get_output_name(2)
			);
		};
#endif
	}
#ifdef VOXEL_ENABLE_FAST_NOISE_2
	{
		struct Params {
			const FastNoise2 *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_2_2D];
		t.name = "FastNoise2_2D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", FastNoise2::get_class_static(), &create_resource_to_variant<FastNoise2>)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<FastNoise2> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(FastNoise2::get_class_static())));
				return;
			}
			noise->update_generator();
			if (!noise->is_valid()) {
				ctx.make_error(String(ZN_TTR("{0} setup is invalid")).format(varray(FastNoise2::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_2_2D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			p.noise->get_noise_2d_series(
					Span<const float>(x.data, x.size),
					Span<const float>(y.data, y.size),
					Span<float>(out.data, out.size)
			);
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			// const Interval x = ctx.get_input(0);
			// const Interval y = ctx.get_input(1);
			const Params p = ctx.get_params<Params>();
			ZN_ASSERT_RETURN(p.noise != nullptr);
			ctx.set_output(0, p.noise->get_estimated_output_range());
		};
	}
	{
		struct Params {
			const FastNoise2 *noise;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_FAST_NOISE_2_3D];
		t.name = "FastNoise2_3D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", FastNoise2::get_class_static(), &create_resource_to_variant<FastNoise2>)
		);

		t.compile_func = [](CompileContext &ctx) {
			Ref<FastNoise2> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(String(ZN_TTR("{0} instance is null")).format(varray(FastNoise2::get_class_static())));
				return;
			}
			noise->update_generator();
			if (!noise->is_valid()) {
				ctx.make_error(String(ZN_TTR("{0} setup is invalid")).format(varray(FastNoise2::get_class_static())));
				return;
			}
			Params p;
			p.noise = *noise;
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_FAST_NOISE_2_3D");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			p.noise->get_noise_3d_series(
					Span<const float>(x.data, x.size),
					Span<const float>(y.data, y.size),
					Span<const float>(z.data, z.size),
					Span<float>(out.data, out.size)
			);
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			// const Interval x = ctx.get_input(0);
			// const Interval y = ctx.get_input(1);
			// const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			ZN_ASSERT_RETURN(p.noise != nullptr);
			ctx.set_output(0, p.noise->get_estimated_output_range());
		};
	}
#endif // VOXEL_ENABLE_FAST_NOISE_2

	{
		struct Params {
			int32_t seed;
			float cell_size;
			float jitter;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_SPOTS_2D];
		t.name = "Spots2D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.inputs.push_back(NodeType::Port("spot_radius", 5.f));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("seed", Variant::INT, 42));
		{
			NodeType::Param p("cell_size", Variant::FLOAT, 32.0);
			p.min_value = 0.01;
			p.max_value = 1000000.0;
			p.has_range = true;
			t.params.push_back(p);
		}
		{
			NodeType::Param p("jitter", Variant::FLOAT, 0.9);
			p.min_value = 0.f;
			p.max_value = 1.f;
			p.has_range = true;
			t.params.push_back(p);
		}

		t.compile_func = [](CompileContext &ctx) {
			Params params;
			params.seed = ctx.get_param(0).operator int();
			params.cell_size = ctx.get_param(1);
			params.jitter = ctx.get_param(2);

			if (params.jitter < 0.f) {
				ctx.make_error(ZN_TTR("Jitter cannot be negative"));
				return;
			}
			if (params.jitter > 1.f) {
				ctx.make_error(ZN_TTR("Jitter must be between 0 and 1"));
				return;
			}

			if (params.cell_size < 0) {
				ctx.make_error(ZN_TTR("Cell size cannot be negative"));
				return;
			}
			if (params.cell_size < 0.01) {
				// To avoid division by zero
				ctx.make_error(ZN_TTR("Cell size is too small"));
				return;
			}

			ctx.set_params(params);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &spot_size = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params params = ctx.get_params<Params>();
			for (unsigned int i = 0; i < out.size; ++i) {
				out.data[i] = SpotNoise::spot_noise_2d(
						Vector2f(x.data[i], y.data[i]), params.cell_size, spot_size.data[i], params.jitter, params.seed
				);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval spot_size = ctx.get_input(2);
			const Params params = ctx.get_params<Params>();
			ctx.set_output(
					0,
					SpotNoise::spot_noise_2d_range(
							Interval2{ x, y }, params.cell_size, spot_size, params.jitter, params.seed
					)
			);
		};

		// TODO Support shader code for the Spots2D node
		// t.shader_gen_func = [](ShaderGenContext &ctx) {
		// };
	}
	{
		struct Params {
			int32_t seed;
			float cell_size;
			float jitter;
		};

		NodeType &t = types[VoxelGraphFunction::NODE_SPOTS_3D];
		t.name = "Spots3D";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.inputs.push_back(NodeType::Port("spot_radius", 5.f));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(NodeType::Param("seed", Variant::INT, 42));
		{
			NodeType::Param p("cell_size", Variant::FLOAT, 32.0);
			p.min_value = 0.01;
			p.max_value = 1000000.0;
			p.has_range = true;
			t.params.push_back(p);
		}
		{
			NodeType::Param p("jitter", Variant::FLOAT, 0.9);
			p.min_value = 0.f;
			p.max_value = 1.f;
			p.has_range = true;
			t.params.push_back(p);
		}

		t.compile_func = [](CompileContext &ctx) {
			Params params;
			params.seed = ctx.get_param(0).operator int();
			params.cell_size = ctx.get_param(1);
			params.jitter = ctx.get_param(2);

			if (params.jitter < 0.f) {
				ctx.make_error(ZN_TTR("Jitter cannot be negative"));
				return;
			}
			if (params.jitter > 1.f) {
				ctx.make_error(ZN_TTR("Jitter must be between 0 and 1"));
				return;
			}

			if (params.cell_size < 0) {
				ctx.make_error(ZN_TTR("Cell size cannot be negative"));
				return;
			}
			if (params.cell_size < 0.01) {
				// To avoid division by zero
				ctx.make_error(ZN_TTR("Cell size is too small"));
				return;
			}

			ctx.set_params(params);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			const Runtime::Buffer &spot_size = ctx.get_input(3);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params params = ctx.get_params<Params>();
			for (unsigned int i = 0; i < out.size; ++i) {
				out.data[i] = SpotNoise::spot_noise_3d(
						Vector3f(x.data[i], y.data[i], z.data[i]),
						params.cell_size,
						spot_size.data[i],
						params.jitter,
						params.seed
				);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Interval spot_size = ctx.get_input(3);
			const Params params = ctx.get_params<Params>();
			ctx.set_output(
					0,
					SpotNoise::spot_noise_3d_range(
							Interval3{ x, y, z }, params.cell_size, spot_size, params.jitter, params.seed
					)
			);
		};

		// TODO Support shader code for the Spots3D node
		// t.shader_gen_func = [](ShaderGenContext &ctx) {
		// };
	}
	{
		// Starfall: base noise with gully erosion (voxel_erosion.h), in metres
		struct Params {
			const ZN_FastNoiseLite *noise;
			ErosionSettings settings;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_EROSION];
		t.name = "Erosion";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", ZN_FastNoiseLite::get_class_static(), &create_resource_to_variant<ZN_FastNoiseLite>)
		);
		t.params.push_back(NodeType::Param("amplitude", Variant::FLOAT, 1000.f)); // 1
		t.params.push_back(NodeType::Param("step", Variant::FLOAT, 100.f)); // 2
		t.params.push_back(NodeType::Param("depth", Variant::FLOAT, 150.f)); // 3
		t.params.push_back(NodeType::Param("size", Variant::FLOAT, 2000.f)); // 4
		t.params.push_back(NodeType::Param("octaves", Variant::INT, 4)); // 5
		t.params.push_back(NodeType::Param("gain", Variant::FLOAT, 0.5f)); // 6
		t.params.push_back(NodeType::Param("lacunarity", Variant::FLOAT, 2.f)); // 7
		t.params.push_back(NodeType::Param("slope_lo", Variant::FLOAT, 0.05f)); // 8
		t.params.push_back(NodeType::Param("slope_hi", Variant::FLOAT, 0.35f)); // 9
		t.params.push_back(NodeType::Param("strength", Variant::FLOAT, 1.f)); // 10
		t.params.push_back(NodeType::Param("seed", Variant::INT, 0)); // 11
		t.params.push_back(NodeType::Param("branch", Variant::FLOAT, 0.5f)); // 12
		t.params.push_back(NodeType::Param("stripes", Variant::FLOAT, 3.f)); // 13

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			Params p;
			p.noise = *noise;
			ErosionSettings &s = p.settings;
			s.amplitude = ctx.get_param(1);
			s.step = ctx.get_param(2);
			s.depth = ctx.get_param(3);
			s.size = ctx.get_param(4);
			s.octaves = ctx.get_param(5);
			s.gain = ctx.get_param(6);
			s.lacunarity = ctx.get_param(7);
			s.slope_lo = ctx.get_param(8);
			s.slope_hi = ctx.get_param(9);
			s.strength = ctx.get_param(10);
			s.seed = ctx.get_param(11);
			s.branch = ctx.get_param(12);
			s.stripes = ctx.get_param(13);
			if (!(s.step > 0.f) || !(s.size > 0.f) || !(s.slope_hi > s.slope_lo) || s.octaves < 0 || s.octaves > 12) {
				ctx.make_error(String(ZN_TTR("Erosion: step and size must be > 0, slope_hi > slope_lo, octaves 0-12")));
				return;
			}
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_EROSION");
			const Runtime::Buffer &x = ctx.get_input(0);
			const Runtime::Buffer &y = ctx.get_input(1);
			const Runtime::Buffer &z = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			for (uint32_t i = 0; i < out.size; ++i) {
				out.data[i] = erosion_height(*p.noise, p.settings, x.data[i], y.data[i], z.data[i]);
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Interval x = ctx.get_input(0);
			const Interval y = ctx.get_input(1);
			const Interval z = ctx.get_input(2);
			const Params p = ctx.get_params<Params>();
			const ErosionSettings &s = p.settings;
			// base noise range × amplitude, plus every gully octave at full depth either way (|val| ≤ 1)
			const Interval base = get_fnl_range_3d(*p.noise, x, y, z) * s.amplitude;
			float gullies = 0.f;
			float amp = s.depth;
			for (int o = 0; o < s.octaves; ++o) {
				gullies += std::abs(amp) * (s.strength > 0.f ? s.strength : 0.f);
				amp *= s.gain;
			}
			ctx.set_output(0, base + Interval(-gullies, gullies));
		};
	}
	{
		// Starfall: base noise with branching gullies (voxel_gullies.h), in metres
		struct Params {
			const ZN_FastNoiseLite *noise;
			GulliesSettings settings;
			float radius;
			// another at every compile: what is kept for one is never read for another
			uint32_t serial;
		};
		NodeType &t = types[VoxelGraphFunction::NODE_GULLIES];
		t.name = "Gullies";
		t.category = CATEGORY_GENERATE;
		t.inputs.push_back(NodeType::Port("x", 0.f, VoxelGraphFunction::AUTO_CONNECT_X));
		t.inputs.push_back(NodeType::Port("y", 0.f, VoxelGraphFunction::AUTO_CONNECT_Y));
		t.inputs.push_back(NodeType::Port("z", 0.f, VoxelGraphFunction::AUTO_CONNECT_Z));
		t.outputs.push_back(NodeType::Port("out"));
		t.params.push_back(
				NodeType::Param("noise", ZN_FastNoiseLite::get_class_static(), &create_resource_to_variant<ZN_FastNoiseLite>)
		);
		t.params.push_back(NodeType::Param("amplitude", Variant::FLOAT, 1000.f)); // 1
		t.params.push_back(NodeType::Param("step", Variant::FLOAT, 100.f)); // 2
		t.params.push_back(NodeType::Param("depth", Variant::FLOAT, 150.f)); // 3
		t.params.push_back(NodeType::Param("size", Variant::FLOAT, 2400.f)); // 4
		t.params.push_back(NodeType::Param("stripes", Variant::FLOAT, 1.3f)); // 5
		t.params.push_back(NodeType::Param("octaves", Variant::INT, 8)); // 6
		t.params.push_back(NodeType::Param("gain", Variant::FLOAT, 0.5f)); // 7
		t.params.push_back(NodeType::Param("lacunarity", Variant::FLOAT, 2.f)); // 8
		t.params.push_back(NodeType::Param("slope", Variant::FLOAT, 0.35f)); // 9
		t.params.push_back(NodeType::Param("follow", Variant::FLOAT, 0.6f)); // 10
		t.params.push_back(NodeType::Param("detail", Variant::FLOAT, 2.f)); // 11
		t.params.push_back(NodeType::Param("weight", Variant::FLOAT, 0.8f)); // 12
		t.params.push_back(NodeType::Param("valley", Variant::FLOAT, -0.6f)); // 13
		t.params.push_back(NodeType::Param("peak", Variant::FLOAT, 0.7f)); // 14
		t.params.push_back(NodeType::Param("round_ridges", Variant::FLOAT, 0.05f)); // 15
		t.params.push_back(NodeType::Param("round_creases", Variant::FLOAT, 0.02f)); // 16
		t.params.push_back(NodeType::Param("seed", Variant::INT, 0)); // 17
		// m: the sphere its inputs lie on, for a tight range analysis; 0: they may be anywhere
		t.params.push_back(NodeType::Param("radius", Variant::FLOAT, 0.f)); // 18

		t.compile_func = [](CompileContext &ctx) {
			Ref<ZN_FastNoiseLite> noise = ctx.get_param(0);
			if (noise.is_null()) {
				ctx.make_error(
						String(ZN_TTR("{0} instance is null")).format(varray(ZN_FastNoiseLite::get_class_static()))
				);
				return;
			}
			Params p;
			p.noise = *noise;
			GulliesSettings &s = p.settings;
			s.amplitude = ctx.get_param(1);
			s.step = ctx.get_param(2);
			s.depth = ctx.get_param(3);
			s.size = ctx.get_param(4);
			s.stripes = ctx.get_param(5);
			s.octaves = ctx.get_param(6);
			s.gain = ctx.get_param(7);
			s.lacunarity = ctx.get_param(8);
			s.slope = ctx.get_param(9);
			s.follow = ctx.get_param(10);
			s.detail = ctx.get_param(11);
			s.weight = ctx.get_param(12);
			s.valley = ctx.get_param(13);
			s.peak = ctx.get_param(14);
			s.round_ridges = ctx.get_param(15);
			s.round_creases = ctx.get_param(16);
			s.seed = ctx.get_param(17);
			p.radius = ctx.get_param(18);
			static std::atomic_uint32_t compiled{ 0 };
			p.serial = ++compiled;
			if (!(s.step > 0.f) || !(s.size > 0.f) || !(s.slope > 0.f) || !(s.peak > s.valley) || s.octaves < 0 ||
				s.octaves > 12) {
				ctx.make_error(String(ZN_TTR("Gullies: step, size and slope must be > 0, peak > valley, octaves 0-12")));
				return;
			}
			ctx.set_params(p);
		};

		t.process_buffer_func = [](Runtime::ProcessBufferContext &ctx) {
			ZN_PROFILE_SCOPE_NAMED("NODE_GULLIES");
			const Runtime::Buffer &xb = ctx.get_input(0);
			const Runtime::Buffer &yb = ctx.get_input(1);
			const Runtime::Buffer &zb = ctx.get_input(2);
			Runtime::Buffer &out = ctx.get_output(0);
			const Params p = ctx.get_params<Params>();
			const ZN_FastNoiseLite &noise = *p.noise;
			GulliesSettings s = p.settings;
			s.octaves = gullies_octaves(s);
			// a look at points read before gives what they had
			const uint32_t *ids = nullptr;
			GulliesKept::Node *kept = GulliesKept::of(p.noise, p.settings, out.size, ids);
			// the base's own octaves too narrow for this look are left out as the gullies' are
			::fast_noise_lite::FastNoiseLite base;
			float share = 1.f;
			const bool narrowed = gullies_base(noise, base, share);
			const auto read = [&](float px, float py, float pz) {
				return narrowed ? base.GetNoise(real_t(px), real_t(py), real_t(pz)) * share : noise.get_noise_3d(px, py, pz);
			};
			GulliesRough *rough = p.radius > 0.f ? GulliesRough::now() : nullptr;
			GulliesRough::Grid *grid = rough != nullptr ? rough->of(p.serial, p.radius) : nullptr;
			if (grid != nullptr) {
				const float *const at[3] = { xb.data, yb.data, zb.data };
				gullies_rough(read, s, p.radius, rough->spacing(), *grid, out.size, at, out.data);
				return;
			}
			if (kept == nullptr) {
				gullies_at(read, s, out.size, xb.data, yb.data, zb.data, out.data);
				return;
			}
			// the points not read there before, worked out together
			static thread_local StdVector<uint32_t> fresh;
			static thread_local StdVector<float> points;
			fresh.clear();
			for (uint32_t i = 0; i < out.size; ++i) {
				const uint32_t id = ids[i];
				// the same place, but for what floats leave uncertain of it (3 cm, 500 km from the middle)
				if (std::abs(kept->x[id] - xb.data[i]) + std::abs(kept->y[id] - yb.data[i]) +
							std::abs(kept->z[id] - zb.data[i]) <
					0.13f) {
					out.data[i] = kept->height[id];
				} else {
					fresh.push_back(i);
				}
			}
			const unsigned int n = fresh.size();
			points.resize(n * 4);
			float *px = points.data();
			float *py = px + n;
			float *pz = py + n;
			float *heights = pz + n;
			for (unsigned int k = 0; k < n; ++k) {
				px[k] = xb.data[fresh[k]];
				py[k] = yb.data[fresh[k]];
				pz[k] = zb.data[fresh[k]];
			}
			gullies_at(read, s, n, px, py, pz, heights);
			for (unsigned int k = 0; k < n; ++k) {
				const uint32_t id = ids[fresh[k]];
				out.data[fresh[k]] = heights[k];
				kept->x[id] = px[k];
				kept->y[id] = py[k];
				kept->z[id] = pz[k];
				kept->height[id] = heights[k];
			}
		};

		t.range_analysis_func = [](Runtime::RangeAnalysisContext &ctx) {
			const Params p = ctx.get_params<Params>();
			const GulliesSettings &s = p.settings;
			// base noise range × amplitude, plus every octave at full depth either way
			// (it is read a step further along each axis too)
			const Interval ahead(0.f, s.step);
			const Interval base =
					get_fnl_range_3d(
							*p.noise, ctx.get_input(0) + ahead, ctx.get_input(1) + ahead, ctx.get_input(2) + ahead
					) *
					s.amplitude;
			float gullies = 0.f;
			float amp = s.depth;
			for (int o = 0; o < s.octaves; ++o) {
				gullies += std::abs(amp);
				amp *= s.gain;
			}
			Interval range = base + Interval(-gullies, gullies);
			// a height tile's square only asks what it can leave out, and is worked out whole anyway
			Interval seen;
			if (p.radius > 0.f && !gullies_in_tile() &&
				gullies_range_on_sphere(
						*p.noise, s, p.radius, p.serial, ctx.get_input(0), ctx.get_input(1), ctx.get_input(2), seen
				)) {
				range = Interval(math::max(range.min, seen.min), math::min(range.max, seen.max));
			}
			ctx.set_output(0, range);
		};
	}
}

} // namespace zylann::voxel::pg
