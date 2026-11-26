package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.config.ResolvedConfig;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import java.util.HashSet;
import java.util.Set;
import org.junit.jupiter.api.Test;

class ScenePreviewTest {
	private static final SceneSpec LEVEL3 = SceneSpec.read(JsonFields.of(JsonFields.parseObject("{\"preset\": \"level3\"}")), "level3");

	@Test
	void aHeightRangeRaisesTheHoneyOnItsColumn() {
		Placement floor = ScenePreview.of(LEVEL3, 778, 0).scene().plan().target();
		ScenePreview raised = ScenePreview.of(LEVEL3, IntRange.of(2), 778, 0);
		Placement honey = raised.scene().plan().target();
		assertNotNull(floor);
		assertNotNull(honey);
		assertEquals(floor.y() + 2, honey.y());
		for (int y = floor.y(); y < honey.y(); y++) {
			int level = y;
			assertTrue(raised.scene().plan().delta().stream().anyMatch(p -> p.x() == honey.x() && p.z() == honey.z() && p.y() == level && BlockPalettes.SUPPORTS.contains(p.state())),
				"a support block under the honey at y " + y);
		}
	}

	@Test
	void theFloorRangeGivesTheFloorPreview() {
		assertEquals(ScenePreview.of(LEVEL3, 778, 3).scene().plan().target(), ScenePreview.of(LEVEL3, ResolvedConfig.Target.FLOOR, 778, 3).scene().plan().target());
	}

	@Test
	void aRangeDrawsSeveralHeightsAcrossScenes() {
		Set<Integer> heights = new HashSet<>();
		for (int index = 0; index < 10; index++) {
			Placement floor = ScenePreview.of(LEVEL3, 778, index).scene().plan().target();
			Placement raised = ScenePreview.of(LEVEL3, new IntRange(1, 3), 778, index).scene().plan().target();
			if (floor != null && raised != null) {
				heights.add(raised.y() - floor.y());
			}
		}

		assertEquals(Set.of(1, 2, 3), heights);
	}

	@Test
	void aResetsTargetObjectGivesTheHeightRange() {
		assertEquals(new IntRange(1, 3), ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{\"height_blocks\": [1, 3]}"))));
		assertEquals(IntRange.of(2), ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{\"height_blocks\": 2}"))));
		assertEquals(ResolvedConfig.Target.FLOOR, ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{}"))));
		assertThrows(RuntimeException.class, () -> ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{\"height_blocks\": [1, 9]}"))));
		assertThrows(RuntimeException.class, () -> ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{\"height\": 1}"))));
	}

	@Test
	void aResetCanAskForTheSceneWithoutHoney() {
		// Fly-brain audit 12: live runs score no-honey scenes too.
		ScenePreview empty = ScenePreview.of(LEVEL3, ResolvedConfig.Target.FLOOR, false, 778, 0);

		assertNull(empty.scene().plan().target());
		assertNotNull(empty.viewpoint());
		assertTrue(ScenePreview.targetPresent(JsonFields.of(JsonFields.parseObject("{}"))));
		assertFalse(ScenePreview.targetPresent(JsonFields.of(JsonFields.parseObject("{\"present\": false}"))));
		assertEquals(IntRange.of(2), ScenePreview.targetHeight(JsonFields.of(JsonFields.parseObject("{\"height_blocks\": 2, \"present\": true}"))));
	}
}
