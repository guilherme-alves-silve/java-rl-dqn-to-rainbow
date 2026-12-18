from manim import *


class PreprocessingPipeline(Scene):
    def construct(self):
        # Title
        title = Text("PreprocessingWrapper Pipeline", font_size=48, weight=BOLD)
        title.to_edge(UP, buff=0.3)
        self.play(Write(title))
        self.wait(0.5)

        # Step 1: Skip Frames
        step1_title = Text("1. Skip Frames", font_size=36, color=BLUE, weight=BOLD)
        step1_title.move_to(UP * 2)

        # Create frame boxes
        frames = VGroup(*[
            Rectangle(width=0.6, height=0.6, color=WHITE, fill_opacity=0.3, stroke_width=2)
            for _ in range(5)
        ]).arrange(RIGHT, buff=0.2)
        frames.move_to(UP * 0.8)

        # Label frames
        frame_labels = VGroup(*[
            Text(f"F{i}", font_size=20).move_to(frames[i])
            for i in range(5)
        ])

        skip_text = Text("skip=4 → Keep every 4th frame", font_size=24, color=YELLOW)
        skip_text.move_to(DOWN * 0.2)

        self.play(Write(step1_title))
        self.play(Create(frames), Write(frame_labels))
        self.play(Write(skip_text))

        # Highlight selected frame
        self.play(
            frames[4].animate.set_color(GREEN).set_stroke(width=4),
            frame_labels[4].animate.set_color(GREEN).scale(1.2)
        )
        self.wait(1)

        # Clear for next step
        self.play(
            FadeOut(step1_title), FadeOut(frames),
            FadeOut(frame_labels), FadeOut(skip_text)
        )

        # Step 2: Grayscale with RGB boxes
        step2_title = Text("2. Grayscale Conversion", font_size=36, color=BLUE, weight=BOLD)
        step2_title.move_to(UP * 2.5)

        # RGB boxes - 3 separate colored boxes
        rgb_group = VGroup()
        colors_rgb = [RED, GREEN, BLUE]
        labels_rgb = ["R", "G", "B"]

        for i, (col, lab) in enumerate(zip(colors_rgb, labels_rgb)):
            box = Rectangle(width=1.2, height=1.2, color=col, fill_opacity=0.6, stroke_width=3)
            label = Text(lab, font_size=24, color=WHITE, weight=BOLD).move_to(box)
            box_group = VGroup(box, label)
            rgb_group.add(box_group)

        rgb_group.arrange(RIGHT, buff=0.15)
        rgb_group.move_to(LEFT * 3.5 + UP * 0.3)

        rgb_label = Text("RGB\n3×210×160\n100,800 values", font_size=18)
        rgb_label.next_to(rgb_group, DOWN, buff=0.3)

        # Arrow
        arrow = Arrow(
            start=rgb_group.get_right() + RIGHT * 0.3,
            end=rgb_group.get_right() + RIGHT * 2.5,
            color=YELLOW,
            stroke_width=6,
            max_tip_length_to_length_ratio=0.15
        )

        # Grayscale box
        gray_box = Rectangle(width=1.8, height=1.8, color=GREY, fill_opacity=0.6, stroke_width=3)
        gray_box.move_to(RIGHT * 3.5 + UP * 0.3)
        gray_label_text = Text("Gray", font_size=24, color=WHITE, weight=BOLD).move_to(gray_box)

        gray_label = Text("Grayscale\n1×210×160\n33,600 values", font_size=18)
        gray_label.next_to(gray_box, DOWN, buff=0.3)

        formula = Text("mean(R, G, B) → Gray", font_size=24, color=YELLOW_C)
        formula.next_to(arrow, UP, buff=0.5)

        self.play(Write(step2_title))
        self.play(Create(rgb_group), Write(rgb_label))
        self.play(Create(arrow), Write(formula))
        self.play(Create(gray_box), Write(gray_label_text), Write(gray_label))
        self.wait(1.5)

        # Clear for next step
        self.play(
            FadeOut(step2_title), FadeOut(rgb_group), FadeOut(rgb_label),
            FadeOut(arrow), FadeOut(formula), FadeOut(gray_box),
            FadeOut(gray_label_text), FadeOut(gray_label)
        )

        # Step 3: Resize
        step3_title = Text("3. Resize Frame", font_size=36, color=BLUE, weight=BOLD)
        step3_title.move_to(UP * 2.5)

        large_box = Rectangle(width=2.5, height=2.5, color=WHITE, fill_opacity=0.3, stroke_width=3)
        large_box.move_to(LEFT * 3 + UP * 0.2)
        large_label = Text("210×160\n33,600 pixels", font_size=24)
        large_label.next_to(large_box, DOWN, buff=0.3)

        arrow2 = Arrow(
            start=large_box.get_right() + RIGHT * 1,
            end=large_box.get_right() + RIGHT * 2.5,
            color=YELLOW,
            stroke_width=6,
            max_tip_length_to_length_ratio=0.15
        )

        small_box = Rectangle(width=1.4, height=1.4, color=WHITE, fill_opacity=0.3, stroke_width=3)
        small_box.move_to(RIGHT * 3.2 + UP * 0.2)
        small_label = Text("84×84\n7,056 pixels", font_size=20)
        small_label.next_to(small_box, DOWN, buff=0.3)

        reduction = Text("↓ 79.0% reduction", font_size=24, color=GREEN, weight=BOLD)
        reduction.next_to(arrow2, UP, buff=0.2)

        self.play(Write(step3_title))
        self.play(Create(large_box), Write(large_label))
        self.play(Create(arrow2), Write(reduction))
        self.play(Create(small_box), Write(small_label))
        self.wait(1)

        # Clear for next step
        self.play(
            FadeOut(step3_title), FadeOut(large_box), FadeOut(large_label),
            FadeOut(arrow2), FadeOut(reduction), FadeOut(small_box), FadeOut(small_label)
        )

        # Step 4: Concatenate Frames
        step4_title = Text("4. Concatenate Frames", font_size=36, color=BLUE, weight=BOLD)
        step4_title.move_to(UP * 2.5)

        # Show 4 frames stacking
        frame_colors = [RED, ORANGE, YELLOW, GREEN]
        concat_frames = VGroup(*[
            Rectangle(width=1.3, height=1.3, color=frame_colors[i], fill_opacity=0.4, stroke_width=3)
            for i in range(4)
        ])

        # Position frames in a row first
        concat_frames.arrange(RIGHT, buff=0.25)
        concat_frames.move_to(UP * 0.5)

        # Add frame numbers
        frame_nums = VGroup(*[
            Text(f"t-{3 - i}", font_size=18, color=WHITE).move_to(concat_frames[i])
            for i in range(4)
        ])

        concat_label = Text("concatenate=4 frames", font_size=24, color=YELLOW)
        concat_label.move_to(DOWN * 0.8)

        self.play(Write(step4_title))
        self.play(Create(concat_frames), Write(frame_nums))
        self.play(Write(concat_label))
        self.wait(0.5)

        # Stack frames with 3D effect
        stacked = VGroup(*[
            Rectangle(width=1.3, height=1.3, color=frame_colors[i], fill_opacity=0.4, stroke_width=3)
            for i in range(4)
        ])

        stacked_nums = VGroup(*[
            Text(f"t-{3 - i}", font_size=18, color=WHITE)
            for i in range(4)
        ])

        for i in range(4):
            offset = i * 0.12
            stacked[i].shift(DOWN * 1.5 + RIGHT * offset + UP * offset)
            stacked_nums[i].move_to(stacked[i])

        result_label = Text("Result: 4×84×84 tensor", font_size=24, color=GREEN, weight=BOLD)
        result_label.move_to(DOWN * 2.8)

        purpose = Text("→ Learns temporal movement patterns", font_size=20, color=BLUE_C)
        purpose.next_to(result_label, DOWN, buff=0.25)

        self.play(
            Transform(concat_frames, stacked),
            Transform(frame_nums, stacked_nums)
        )
        self.play(Write(result_label), Write(purpose))
        self.wait(2)

        # Final summary
        self.play(
            FadeOut(step4_title), FadeOut(concat_frames), FadeOut(frame_nums),
            FadeOut(concat_label), FadeOut(result_label), FadeOut(purpose)
        )

        summary = VGroup(
            Text("Pipeline Summary", font_size=36, color=YELLOW, weight=BOLD),
            Text("", font_size=10),  # Spacer
            Text("• Skip frames → Reduce redundancy", font_size=26),
            Text("• Grayscale → 3× faster processing", font_size=26),
            Text("• Resize → 79% smaller data", font_size=26),
            Text("• Concatenate → Learn movement", font_size=26)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        summary.move_to(ORIGIN)

        self.play(Write(summary))
        self.wait(3)

        self.play(FadeOut(summary), FadeOut(title))
