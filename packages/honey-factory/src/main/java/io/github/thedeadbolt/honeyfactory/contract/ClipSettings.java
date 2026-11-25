package io.github.thedeadbolt.honeyfactory.contract;

import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.clip.ClipCodec;
import io.github.thedeadbolt.honeyfactory.clip.ClipCodecs;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import org.jspecify.annotations.Nullable;

/**
 * A clip dataset's {@code generator.clips} (M12-2): how clips are driven, labelled and
 * stored. It is part of the resolved configuration, so it enters the configuration hash.
 *
 * @param ticks the length of each clip type in ticks; an approach may end sooner, once it has
 *     reached the honey and lingered {@code approachLingerTicks}
 * @param mix relative weights of the clip types drawn for target-present scenes; a
 *     target-absent scene's clips are {@link ClipType#NO_HONEY}
 */
public record ClipSettings(
	int framesPerTick,
	int clipsPerScene,
	int attemptsPerClip,
	Map<ClipType, Integer> ticks,
	int approachLingerTicks,
	Map<ClipType, Double> mix,
	Drift drift,
	Teacher teacher,
	MotorLimits motor,
	ClipCodec codec,
	/** Whether an external student drives the teacher's ticks (ADR 0033); written only when true. */
	boolean student,
	/**
	 * The share of approach and pass-by clips that start facing a random way instead of the
	 * honey (dataset bias 1); 0 in configurations written before it existed.
	 */
	double turnedStartFraction,
	/**
	 * The distance range detour and search clips draw their start from, or null for the
	 * viewpoints' range (dataset bias 7: still viewpoints span only 3–16 blocks).
	 */
	@Nullable DistanceRange hiddenStartDistance
) {
	/** A distance range in blocks. */
	public record DistanceRange(double min, double max) {
		public DistanceRange {
			if (!(min >= 0.0 && min <= max && Double.isFinite(max))) {
				throw new IllegalArgumentException("a distance range needs 0 <= min <= max");
			}
		}
	}

	/** The settings key of {@link #hiddenStartDistance}. */
	public static final String HIDDEN_START_DISTANCE = "hidden_start_distance_blocks";

	/** {@link #hiddenStartDistance} as {@code [min, max]}, or null. */
	public double @Nullable [] hiddenStartDistanceBlocks() {
		return this.hiddenStartDistance == null ? null : new double[] {this.hiddenStartDistance.min(), this.hiddenStartDistance.max()};
	}

	/** The settings key of {@link #turnedStartFraction}. */
	public static final String TURNED_START_FRACTION = "turned_start_fraction";
	/** Half of approach and pass-by starts face away, so turning to the honey is taught too. */
	static final double DEFAULT_TURNED_START_FRACTION = 0.5;

	/** The optional settings key that turns on student driving. */
	public static final String STUDENT = "student";
	/** The teacher member naming its kind (ADR 0034); written only for a non-default teacher. */
	public static final String TEACHER_KIND = "kind";
	/** {@code clips.teacher} member: the angle the honey must span to count as seen; absent in datasets made before it existed (0). */
	public static final String MIN_VISIBLE_DEGREES = "min_visible_degrees";
	/** The default minimum angle: about half the fly's ommatidial spacing (5.4 degrees). */
	public static final double DEFAULT_MIN_VISIBLE_DEGREES = 2.5;

	/** Clip types a target-present scene draws from, in mix order. */
	public static final List<ClipType> PRESENT_TYPES = List.of(ClipType.APPROACH, ClipType.PASS_BY, ClipType.SCAN, ClipType.OCCLUSION, ClipType.DETOUR, ClipType.SEARCH);

	/**
	 * The default RGB quality: lossy H.264 at CRF 18 kept the second pilot's frames above 46 dB
	 * PSNR while storing them 24–47 times smaller than lossless. Masks are always lossless.
	 */
	static final int DEFAULT_CRF = 18;

	/**
	 * A search's default length: time to find the honey, then walk to it. At 200 ticks every
	 * teacher on the level-3 bench missed about 30% of hidden starts, A* included; at 400 the
	 * misses fell to 3 or 4 of 57, so 200 cut searches short rather than measuring them.
	 */
	static final int SEARCH_TICKS = 400;
	/**
	 * An occlusion's default length: the walk to cover takes about 50 ticks, and the third
	 * pilot's teacher still needed up to 50 more after 100 to walk back to the honey.
	 */
	static final int OCCLUSION_TICKS = 160;
	/**
	 * An approach's or detour's default length: at 100 the fourth pilot had five timeouts within
	 * 60 ticks of the honey, and at 160 the fifth still had four closing in, one round a building.
	 */
	static final int APPROACH_TICKS = 200;

	public ClipSettings {
		ticks = Map.copyOf(ticks);
		mix = Map.copyOf(mix);
	}

	/**
	 * Temporally correlated departures from the teacher's command.
	 *
	 * @param rate the expected share of ticks drifting, in [0, 1)
	 * @param meanTicks the mean length of one drift episode
	 * @param hazardFraction the share of episodes that push towards the nearest ledge or wall
	 *     within reach, so the data holds the teacher recovering near hazards
	 */
	public record Drift(double rate, double meanTicks, double maxTurnRate, double maxForward, double hazardFraction) {
		/** Drift without hazard episodes. */
		public Drift(double rate, double meanTicks, double maxTurnRate, double maxForward) {
			this(rate, meanTicks, maxTurnRate, maxForward, 0.0);
		}
	}

	/**
	 * @param minVisiblePixels the visible target pixels at or above which the teacher sees the honey
	 * @param reacquireTicks how long the teacher searches around the last sighting once back there (or, with no known way back, after losing the honey) before it searches everywhere
	 * @param reachDistanceBlocks how close, horizontally from the eye, counts as reaching the honey
	 * @param minVisibleDegrees the angle the honey's visible part must span, as well, to count as
	 *     seen (dataset issue 13): the side of a square with its visible pixels' solid angle; 0 for none
	 */
	public record Teacher(int minVisiblePixels, int reacquireTicks, double reachDistanceBlocks, TeacherKind kind, double minVisibleDegrees) {
		public Teacher {
			if (!(minVisibleDegrees >= 0.0 && minVisibleDegrees < 180.0)) {
				throw new IllegalArgumentException("minVisibleDegrees must be in [0, 180), got " + minVisibleDegrees);
			}
		}

		/** The realizable (A*) teacher, as before ADR 0034, with no minimum angle. */
		public Teacher(int minVisiblePixels, int reacquireTicks, double reachDistanceBlocks) {
			this(minVisiblePixels, reacquireTicks, reachDistanceBlocks, TeacherKind.REALIZABLE, 0.0);
		}

		/** A teacher with no minimum angle, as datasets made before it had. */
		public Teacher(int minVisiblePixels, int reacquireTicks, double reachDistanceBlocks, TeacherKind kind) {
			this(minVisiblePixels, reacquireTicks, reachDistanceBlocks, kind, 0.0);
		}
	}

	/**
	 * Which teacher drives and labels a dataset: the realizable teacher, planning over what it
	 * has seen (the default, written only when not chosen), the reactive teacher of ADR 0034,
	 * steering by what the fly can sense now, or the hybrid: reactive steering with A* over
	 * the seen map when it stops making progress (issue #42).
	 */
	public enum TeacherKind implements JsonEnum {
		REALIZABLE,
		REACTIVE,
		HYBRID;

		public static TeacherKind fromJson(String name) {
			return JsonEnum.parse(TeacherKind.class, name);
		}
	}

	/** The M12-2 defaults for a clip dataset. */
	public static ClipSettings defaults() {
		Map<ClipType, Integer> ticks = new EnumMap<>(ClipType.class);
		for (ClipType type : ClipType.values()) {
			ticks.put(type, switch (type) {
				case SEARCH -> SEARCH_TICKS;
				case OCCLUSION -> OCCLUSION_TICKS;
				case APPROACH, DETOUR -> APPROACH_TICKS;
				// Long enough to scan a full turn and then search the arena (no-honey clips were 32 ticks).
				case NO_HONEY -> SEARCH_TICKS;
				default -> 32;
			});
		}

		// Scripted clips (scan, pass-by) are 15% of a dataset with 20% target-absent scenes; M13 decides by ablation whether to keep them.
		Map<ClipType, Double> mix = new EnumMap<>(ClipType.class);
		mix.put(ClipType.APPROACH, 0.30);
		mix.put(ClipType.PASS_BY, 0.075);
		mix.put(ClipType.SCAN, 0.075);
		mix.put(ClipType.OCCLUSION, 0.10);
		mix.put(ClipType.DETOUR, 0.15);
		mix.put(ClipType.SEARCH, 0.15);
		return new ClipSettings(3, 4, 20, ticks, 8, mix, new Drift(0.10, 6.0, 6.0, 0.5, 0.3), new Teacher(50, 60, 1.5, TeacherKind.REALIZABLE, DEFAULT_MIN_VISIBLE_DEGREES), MotorLimits.DEFAULT, new ClipCodec.H264Lossy(DEFAULT_CRF), false,
			DEFAULT_TURNED_START_FRACTION, null);
	}

	/** The ticks a clip of {@code type} may run. */
	public int ticks(ClipType type) {
		return this.ticks.get(type);
	}

	public JsonObject toJson() {
		JsonObject json = new JsonObject();
		json.addProperty("frames_per_tick", this.framesPerTick);
		json.addProperty("clips_per_scene", this.clipsPerScene);
		json.addProperty("attempts_per_clip", this.attemptsPerClip);
		JsonObject ticks = new JsonObject();
		for (ClipType type : ClipType.values()) {
			ticks.addProperty(type.jsonName(), this.ticks.get(type));
		}

		json.add("ticks", ticks);
		json.addProperty("approach_linger_ticks", this.approachLingerTicks);
		JsonObject mix = new JsonObject();
		for (ClipType type : PRESENT_TYPES) {
			mix.addProperty(type.jsonName(), this.mix.get(type));
		}

		json.add("mix", mix);
		JsonObject drift = new JsonObject();
		drift.addProperty("rate", this.drift.rate());
		drift.addProperty("mean_ticks", this.drift.meanTicks());
		drift.addProperty("max_turn_rate", this.drift.maxTurnRate());
		drift.addProperty("max_forward", this.drift.maxForward());
		drift.addProperty("hazard_fraction", this.drift.hazardFraction());
		json.add("drift", drift);
		JsonObject teacher = new JsonObject();
		teacher.addProperty("min_visible_pixels", this.teacher.minVisiblePixels());
		teacher.addProperty("reacquire_ticks", this.teacher.reacquireTicks());
		teacher.addProperty("reach_distance_blocks", this.teacher.reachDistanceBlocks());
		if (this.teacher.kind() != TeacherKind.REALIZABLE) {
			teacher.addProperty(TEACHER_KIND, this.teacher.kind().jsonName());
		}

		if (this.teacher.minVisibleDegrees() > 0.0) {
			teacher.addProperty(MIN_VISIBLE_DEGREES, this.teacher.minVisibleDegrees());
		}

		json.add("teacher", teacher);
		JsonObject motor = new JsonObject();
		motor.addProperty("max_turn_rate", this.motor.maxTurnRate());
		motor.addProperty("max_turn_accel", this.motor.maxTurnAccel());
		motor.addProperty("max_pitch_rate", this.motor.maxPitchRate());
		motor.addProperty("max_pitch_accel", this.motor.maxPitchAccel());
		json.add("motor", motor);
		json.add("codec", this.codec.toJson());
		if (this.student) {
			json.addProperty(STUDENT, true);
		}

		json.addProperty(TURNED_START_FRACTION, this.turnedStartFraction);
		if (this.hiddenStartDistance != null) {
			json.add(HIDDEN_START_DISTANCE, JsonWrite.array(this.hiddenStartDistance.min(), this.hiddenStartDistance.max()));
		}

		return json;
	}

	/**
	 * Parses and checks {@code generator.clips}.
	 *
	 * @throws ContractException naming the first member out of range
	 */
	public static ClipSettings fromJson(JsonFields clips) {
		JsonFields ticksFields = clips.object("ticks");
		Map<ClipType, Integer> ticks = new EnumMap<>(ClipType.class);
		for (ClipType type : ClipType.values()) {
			// Search came after the first clip datasets; theirs leave it out.
			ticks.put(type, type == ClipType.SEARCH && !ticksFields.has(type.jsonName()) ? SEARCH_TICKS : ticksFields.integer32(type.jsonName(), 1, 100_000));
		}

		JsonFields mixFields = clips.object("mix");
		Map<ClipType, Double> mix = new EnumMap<>(ClipType.class);
		double total = 0.0;
		for (ClipType type : PRESENT_TYPES) {
			double weight = type == ClipType.SEARCH && !mixFields.has(type.jsonName()) ? 0.0 : mixFields.decimal(type.jsonName(), 0.0, 1.0e6);
			mix.put(type, weight);
			total += weight;
		}

		if (!(total > 0.0)) {
			throw clips.error("mix", "needs a positive weight");
		}

		JsonFields drift = clips.object("drift");
		JsonFields teacher = clips.object("teacher");
		JsonFields motor = clips.object("motor");
		double tiny = Double.MIN_VALUE;
		ClipCodec codec;
		try {
			codec = ClipCodecs.fromJson(clips.object("codec").raw());
		} catch (IllegalArgumentException e) {
			throw clips.error("codec", e.getMessage());
		}

		if (clips.object("codec").has("crf") && !(codec instanceof ClipCodec.H264Lossy)) {
			throw clips.object("codec").error("crf", "applies to " + ClipCodec.H264Lossy.NAME + " only");
		}

		return new ClipSettings(
			clips.integer32("frames_per_tick", 1, 8),
			clips.integer32("clips_per_scene", 1, Ids.MAX_CLIPS),
			clips.integer32("attempts_per_clip", 1, ClipSeeds.MAX_ATTEMPTS - 1),
			ticks,
			clips.integer32("approach_linger_ticks", 0, 100_000),
			mix,
			new Drift(drift.decimal("rate", 0.0, Math.nextDown(1.0)), drift.decimal("mean_ticks", 1.0, 1.0e6), drift.decimal("max_turn_rate", 0.0, 1.0e6), drift.decimal("max_forward", 0.0, 1.0),
				drift.decimal("hazard_fraction", 0.0, 1.0)),
			new Teacher(teacher.integer32("min_visible_pixels", 0, Integer.MAX_VALUE), teacher.integer32("reacquire_ticks", 0, 100_000), teacher.decimal("reach_distance_blocks", tiny, 1.0e6),
				teacher.has(TEACHER_KIND) ? teacher.enumValue(TEACHER_KIND, TeacherKind::fromJson) : TeacherKind.REALIZABLE,
				teacher.has(MIN_VISIBLE_DEGREES) ? teacher.decimal(MIN_VISIBLE_DEGREES, 0.0, Math.nextDown(180.0)) : 0.0),
			new MotorLimits(motor.decimal("max_turn_rate", tiny, 1.0e6), motor.decimal("max_turn_accel", tiny, 1.0e6), motor.decimal("max_pitch_rate", tiny, 1.0e6), motor.decimal("max_pitch_accel", tiny, 1.0e6)),
			codec,
			clips.bool(STUDENT, false),
			clips.has(TURNED_START_FRACTION) ? clips.decimal(TURNED_START_FRACTION, 0.0, 1.0) : 0.0,
			hiddenStartDistance(clips)
		);
	}

	private static @Nullable DistanceRange hiddenStartDistance(JsonFields clips) {
		if (!clips.has(HIDDEN_START_DISTANCE)) {
			return null;
		}

		double[] bounds = clips.decimals(HIDDEN_START_DISTANCE, 2);
		try {
			return new DistanceRange(bounds[0], bounds[1]);
		} catch (IllegalArgumentException e) {
			throw clips.error(HIDDEN_START_DISTANCE, e.getMessage());
		}
	}
}
