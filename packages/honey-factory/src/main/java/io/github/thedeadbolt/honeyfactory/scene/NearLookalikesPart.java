package io.github.thedeadbolt.honeyfactory.scene;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Look-alike blocks ({@link BlockPalettes#DISTRACTORS}: honeycomb, yellow and orange concrete,
 * terracotta and wool, sponge, gold) right around the target ({@code near_lookalikes},
 * dataset bias 4). Every other part keeps look-alikes two or three cells from the honey, so
 * without this a model could learn "the yellow block with room around it" instead of what
 * honey looks like.
 *
 * <p>With probability {@code fraction} a scene draws {@code count} look-alikes, each a material
 * and a free cell within {@code radius} (Chebyshev) of the aim, never the aim's own column; a
 * look-alike is one or two blocks tall. Parts are built the same with and without the target,
 * so a target-absent scene has the same look-alikes round its empty cell.
 */
public record NearLookalikesPart(double fraction, IntRange count, int radius) implements LayoutPart {
	public static final String TYPE = "near_lookalikes";
	public static final NearLookalikesPart DEFAULT = new NearLookalikesPart(0.5, new IntRange(1, 3), 2);

	public NearLookalikesPart {
		if (!(fraction >= 0.0 && fraction <= 1.0) || radius < 1) {
			throw new IllegalArgumentException("fraction must lie in [0, 1] and radius be at least 1");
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
		JsonArray placed = new JsonArray();
		if (random.nextDouble() < this.fraction) {
			int[] aim = context.aim();
			int wanted = this.count.draw(random);
			for (int i = 0; i < wanted; i++) {
				List<int[]> cells = new ArrayList<>();
				for (int dx = -this.radius; dx <= this.radius; dx++) {
					for (int dz = -this.radius; dz <= this.radius; dz++) {
						if ((dx != 0 || dz != 0) && layout.free(aim[0] + dx, aim[2] + dz, 1)) {
							cells.add(new int[] {aim[0] + dx, aim[2] + dz});
						}
					}
				}

				if (cells.isEmpty()) {
					break;
				}

				int[] cell = cells.get(random.nextInt(cells.size()));
				String material = BlockPalettes.pick(random, BlockPalettes.DISTRACTORS);
				int height = 1 + random.nextInt(2);
				layout.column(cell[0], cell[1], height, material);
				JsonObject one = new JsonObject();
				one.addProperty("material", material);
				one.addProperty("dx", cell[0] - aim[0]);
				one.addProperty("dz", cell[1] - aim[2]);
				one.addProperty("height", height);
				placed.add(one);
			}
		}

		context.drawn().add("lookalikes", placed);
	}

	@Override
	public JsonObject settingsJson() {
		JsonObject json = new JsonObject();
		json.addProperty("fraction", this.fraction);
		json.add("count", this.count.toJson());
		json.addProperty("radius", this.radius);
		return json;
	}

	static NearLookalikesPart read(JsonFields fields) {
		fields.rejectUnknown(Set.of("type", "fraction", "count", "radius"));
		return new NearLookalikesPart(fields.has("fraction") ? fields.decimal("fraction", 0.0, 1.0) : DEFAULT.fraction(), IntRange.read(fields, "count", 0, 24, DEFAULT.count()),
			fields.integer32("radius", 1, 8, DEFAULT.radius()));
	}
}
