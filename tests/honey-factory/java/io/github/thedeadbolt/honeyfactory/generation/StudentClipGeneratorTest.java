package io.github.thedeadbolt.honeyfactory.generation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.clip.Student;
import io.github.thedeadbolt.honeyfactory.config.ConfigResolver;
import io.github.thedeadbolt.honeyfactory.config.ResolvedConfig;
import io.github.thedeadbolt.honeyfactory.contract.ClipRecord;
import io.github.thedeadbolt.honeyfactory.contract.ClipType;
import io.github.thedeadbolt.honeyfactory.contract.Driver;
import io.github.thedeadbolt.honeyfactory.contract.FrameRecord;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.dataset.ClipValidator;
import io.github.thedeadbolt.honeyfactory.dataset.DatasetWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** ADR 0033: a student drives the teacher's ticks, the teacher still labels them, and the dataset stays valid. */
class StudentClipGeneratorTest {
	private static final Clock CLOCK = Clock.fixed(Instant.parse("2026-11-24T12:00:00Z"), ZoneOffset.UTC);
	private static final StorageBudget.DiskSpace DISK = path -> 1L << 50;
	private static final MotorCommand WALK_AND_TURN = new MotorCommand(1.0, 0.0, 3.0, 0.0, false, 0);

	@TempDir
	Path temp;

	/** Walks forward turning right whatever it sees, and records what it was told. */
	static final class RecordingStudent implements Student {
		final List<String> started = new ArrayList<>();
		final List<String> ended = new ArrayList<>();
		final List<Observation> observations = new ArrayList<>();

		@Override
		public CompletableFuture<Void> clipStarted(ClipStart start) {
			this.started.add(start.clipId());
			return CompletableFuture.completedFuture(null);
		}

		@Override
		public CompletableFuture<MotorCommand> command(Observation observation) {
			this.observations.add(observation);
			return CompletableFuture.completedFuture(WALK_AND_TURN);
		}

		@Override
		public CompletableFuture<Void> clipEnded(ClipRecord clip) {
			this.ended.add(clip.clipId());
			return CompletableFuture.completedFuture(null);
		}
	}

	private ResolvedConfig config(Path root, boolean student) {
		return ConfigResolver.resolve(("""
			{
			  "dataset": {"name": "student-unit", "seed": 11, "difficulty": 3},
			  "capture": {"width": 64, "height": 32, "cube_face_size": 16},
			  "quotas": {"accepted_scenes": 3, "scene_attempts_per_accepted_scene": 3},
			  "target": {"present_fraction": 1.0},
			  "splits": {"train": 0.5, "validation": 0.5, "test": 0.0},
			  "clips": {"clips_per_scene": 3, "frames_per_tick": 2, "student": %s,
			            "ticks": {"approach": 12, "pass_by": 6, "scan": 6, "occlusion": 10, "detour": 12, "no_honey": 6},
			            "approach_linger_ticks": 2, "teacher": {"min_visible_pixels": 1}},
			  "output": {"root": "%s", "free_space_reserve_bytes": 1000000}
			}
			""").formatted(student, root.toString().replace("\\", "\\\\")));
	}

	private static DatasetGenerator.Result run(ClipGenerator generator, ScriptedClipEnvironment environment) throws IOException {
		CompletableFuture<DatasetGenerator.Result> result = generator.start();
		environment.pumpUntil(result);
		return result.join();
	}

	@Test
	void theStudentDrivesTheTeachersTicksAndTheTeacherStillLabelsThem() throws IOException {
		ScriptedClipEnvironment environment = new ScriptedClipEnvironment();
		RecordingStudent student = new RecordingStudent();
		environment.student = student;

		DatasetGenerator.Result result = run(new ClipGenerator(config(this.temp.resolve("s"), true), environment, CLOCK, DISK), environment);

		assertNull(result.failure(), () -> result.failure() + " " + result.validationErrors());
		assertEquals(List.of(), ClipValidator.validate(result.directory()).errors());
		List<String> lines = Files.readAllLines(result.directory().resolve(DatasetWriter.CLIPS), StandardCharsets.UTF_8);
		List<String> clipIds = new ArrayList<>();
		int studentTicks = 0;
		for (String line : lines) {
			ClipRecord clip = ClipRecord.fromJson(JsonFields.parseObject(line));
			clipIds.add(clip.clipId());
			int scripted = clip.summary().ticksByDriver().get(Driver.SCRIPT);
			int driven = clip.summary().ticksByDriver().get(Driver.STUDENT);
			assertEquals(0, clip.summary().ticksByDriver().get(Driver.TEACHER), clip.clipId());
			assertEquals(0, clip.summary().ticksByDriver().get(Driver.TEACHER_DRIFT), clip.clipId());
			assertEquals(clip.tickCount(), scripted + driven, clip.clipId());
			if (clip.clipType() == ClipType.APPROACH || clip.clipType() == ClipType.DETOUR) {
				assertEquals(clip.tickCount(), driven, clip.clipId() + " is all student");
			}

			studentTicks += driven;
			for (String frameLine : Files.readAllLines(result.directory().resolve(clip.frames().path()), StandardCharsets.UTF_8)) {
				FrameRecord frame = FrameRecord.fromJson(JsonFields.parseObject(frameLine));
				FrameRecord.TickLabels labels = frame.tickLabels();
				if (labels != null) {
					assertNotNull(labels.clearance(), "every tick label carries the clearance rays (ADR 0034)");
				}

				if (labels != null && labels.driver() == Driver.STUDENT) {
					assertNotNull(labels.teacher(), "the teacher labels a student tick");
					if (!labels.guarded()) {
						assertEquals(WALK_AND_TURN, labels.executed(), "the student's command runs unless the edge guard stops it");
					}
				}
			}
		}

		assertTrue(studentTicks > 0);
		assertEquals(studentTicks, student.observations.size(), "one question per student tick");
		for (Student.Observation observation : student.observations) {
			assertEquals(64, observation.frame().images().width());
			assertNotNull(observation.teacher());
		}

		assertEquals(clipIds, student.ended);
		assertTrue(student.started.containsAll(clipIds));
	}

	@Test
	void aStudentDatasetNeedsAStudent() {
		ScriptedClipEnvironment environment = new ScriptedClipEnvironment();

		assertThrows(IllegalStateException.class, () -> run(new ClipGenerator(config(this.temp.resolve("n"), true), environment, CLOCK, DISK), environment));
	}
}
