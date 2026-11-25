package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;
import org.junit.jupiter.api.Test;

/** Dataset bias 5: hiding structures also hug cells that are not the honey's. */
class DecoyStructuresPartTest {
	private static RecipeGenerator generator(double lookalikeFraction) {
		SceneSpec spec = SceneSpec.read(JsonFields.of(JsonFields.parseObject("""
			{"preset": "level3", "base": {"type": "platform", "floor": "minecraft:light_gray_concrete"},
			 "parts": [{"type": "decoy_structures", "count": 2, "clearance": 4, "lookalike_fraction": %s}], "sight": "any"}
			""".formatted(lookalikeFraction))), "level3");
		ResolvedConfigView defaults = new ResolvedConfigView();
		return new RecipeGenerator(spec, defaults.arena(), defaults.states(), defaults.viewpoints(), defaults.projection());
	}

	/** The preview defaults, by the accessor ScenePreview exposes to this package. */
	private record ResolvedConfigView() {
		io.github.thedeadbolt.honeyfactory.config.ResolvedConfig.Arena arena() {
			return ScenePreview.defaults().arena();
		}

		java.util.List<String> states() {
			return ScenePreview.defaults().target().allowedBlockStates();
		}

		io.github.thedeadbolt.honeyfactory.config.ResolvedConfig.Viewpoints viewpoints() {
			return ScenePreview.defaults().viewpoints();
		}

		io.github.thedeadbolt.honeyfactory.capture.CaptureProjection projection() {
			return ScenePreview.defaults().projection();
		}
	}

	@Test
	void decoysHugCellsAwayFromTheHoney() {
		RecipeGenerator generator = generator(1.0);
		int decoys = 0;
		for (int index = 0; index < 20; index++) {
			GeneratedScene scene = generator.scene(SceneSeeds.derive(7, index, 0), true);
			int[] aim = scene.aimBlock();
			for (var one : scene.layoutParameters().getAsJsonArray("parts").get(0).getAsJsonObject().getAsJsonArray("decoys")) {
				JsonObject decoy = one.getAsJsonObject();
				int cx = aim[0] + decoy.get("dx").getAsInt();
				int cz = aim[2] + decoy.get("dz").getAsInt();
				assertTrue(Math.max(Math.abs(cx - aim[0]), Math.abs(cz - aim[2])) >= 4, "a decoy away from the honey");
				String lookalike = decoy.get("lookalike").getAsString();
				assertTrue(scene.plan().delta().contains(new Placement(cx, LayoutBuilder.GROUND_Y, cz, lookalike)), "a look-alike at the decoy's centre");
				String material = decoy.get("structure_material").getAsString();
				assertTrue(scene.plan().delta().stream().anyMatch(p -> p.state().equals(material) && Math.max(Math.abs(p.x() - cx), Math.abs(p.z() - cz)) == 1),
					"the decoy's structure hugs its centre");
				decoys++;
			}
		}

		assertTrue(decoys >= 30, "most scenes fit two decoys: " + decoys);
	}

	@Test
	void decoysAreTheSameWithoutTheHoney() {
		RecipeGenerator generator = generator(0.5);
		for (int index = 0; index < 20; index++) {
			SceneSeeds seeds = SceneSeeds.derive(7, index, 0);
			GeneratedScene present = generator.scene(seeds, true);
			GeneratedScene absent = generator.scene(seeds, false);
			java.util.List<Placement> withoutHoney = new java.util.ArrayList<>(present.plan().delta());
			withoutHoney.remove(present.plan().target());
			assertTrue(withoutHoney.equals(absent.plan().delta()), "scene " + index);
		}
	}
}
