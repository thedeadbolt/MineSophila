package io.github.thedeadbolt.honeyfactory.scene;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import java.util.Set;

/**
 * Hiding structures round cells other than the target's ({@code decoy_structures}, dataset
 * bias 5). The level-3 hiding structure always hugs the honey's cell, so without decoys "the
 * hugging structure" marks where the honey is without seeing it.
 *
 * <p>Draws {@code count} decoys. Each takes a centre cell at least {@code clearance} cells
 * (Chebyshev) from the aim whose eight neighbours are free, puts a look-alike block
 * ({@link BlockPalettes#DISTRACTORS}) on it with probability {@code lookalikeFraction}, and
 * builds a hiding structure round it exactly as {@link HidingStructurePart} does round the aim:
 * a material from {@link BlockPalettes#STRUCTURES}, a kind and a side. A decoy without a free
 * centre is skipped.
 */
public record DecoyStructuresPart(IntRange count, int clearance, double lookalikeFraction) implements LayoutPart {
	public static final String TYPE = "decoy_structures";
	public static final DecoyStructuresPart DEFAULT = new DecoyStructuresPart(new IntRange(1, 2), 4, 0.5);
	private static final int TRIES = 64;

	public DecoyStructuresPart {
		if (clearance < 3 || !(lookalikeFraction >= 0.0 && lookalikeFraction <= 1.0)) {
			throw new IllegalArgumentException("clearance must be at least 3 and lookalike_fraction lie in [0, 1]");
		}
	}

	@Override
	public String type() {
		return TYPE;
	}

	@Override
	public void build(Context context) {
		SeededRandom random = context.random();
		LayoutBuilder layout = context.layout();
		JsonArray decoys = new JsonArray();
		int wanted = this.count.draw(random);
		for (int i = 0; i < wanted; i++) {
			int[] centre = centre(layout, random);
			if (centre == null) {
				continue;
			}

			JsonObject decoy = new JsonObject();
			int[] aim = context.aim();
			decoy.addProperty("dx", centre[0] - aim[0]);
			decoy.addProperty("dz", centre[2] - aim[2]);
			if (random.nextDouble() < this.lookalikeFraction) {
				String lookalike = BlockPalettes.pick(random, BlockPalettes.DISTRACTORS);
				layout.column(centre[0], centre[2], 1, lookalike);
				decoy.addProperty("lookalike", lookalike);
			}

			String material = BlockPalettes.pick(random, BlockPalettes.STRUCTURES);
			String kind = HidingStructurePart.KINDS.get(random.nextInt(HidingStructurePart.KINDS.size()));
			int side = random.nextInt(HidingStructurePart.SIDES.length);
			decoy.addProperty("structure", kind);
			decoy.addProperty("structure_side", side);
			decoy.addProperty("structure_material", material);
			HidingStructurePart.around(layout, random, centre, kind, side, material, decoy);
			decoys.add(decoy);
		}

		context.drawn().add("decoys", decoys);
	}

	/** A centre at least {@code clearance} from the aim with itself and its neighbours free, or null. */
	private int[] centre(LayoutBuilder layout, SeededRandom random) {
		for (int attempt = 0; attempt < TRIES; attempt++) {
			int x = random.nextInt(layout.width());
			int z = random.nextInt(layout.length());
			boolean free = true;
			for (int dx = -1; dx <= 1 && free; dx++) {
				for (int dz = -1; dz <= 1 && free; dz++) {
					free = layout.free(x + dx, z + dz, this.clearance - 1);
				}
			}

			if (free && layout.free(x, z, this.clearance)) {
				return new int[] {x, LayoutBuilder.GROUND_Y, z};
			}
		}

		return null;
	}

	@Override
	public JsonObject settingsJson() {
		JsonObject json = new JsonObject();
		json.add("count", this.count.toJson());
		json.addProperty("clearance", this.clearance);
		json.addProperty("lookalike_fraction", this.lookalikeFraction);
		return json;
	}

	static DecoyStructuresPart read(JsonFields fields) {
		fields.rejectUnknown(Set.of("type", "count", "clearance", "lookalike_fraction"));
		return new DecoyStructuresPart(IntRange.read(fields, "count", 0, 16, DEFAULT.count()), fields.integer32("clearance", 3, 256, DEFAULT.clearance()),
			fields.has("lookalike_fraction") ? fields.decimal("lookalike_fraction", 0.0, 1.0) : DEFAULT.lookalikeFraction());
	}
}
