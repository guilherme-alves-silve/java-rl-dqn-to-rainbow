"""
manim -pql manim_preprocess_pong.py PreprocessingPipeline
"""
from manim import *

STEPS = ["Skip + Max (flicker fix)", "Gray", "Resize", "Stack"]


def label(text, size=20, color=WHITE, **kwargs):
    return Text(text, font_size=size, color=color, **kwargs)


def box(text, color, width=1.4, height=1.4, size=18):
    rect = Rectangle(width=width, height=height, color=color, fill_opacity=0.35)
    return VGroup(rect, label(text, size).move_to(rect))


def arrow(a, b):
    return Arrow(a.get_right(), b.get_left(), buff=0.15, color=YELLOW,
                 max_tip_length_to_length_ratio=0.2)


def pong_frame(player=False, enemy=False, ball_x=0.0):
    """Abstract Pong screen; flickering sprites may be missing."""
    screen = Rectangle(width=3.0, height=2.4, color=GREY, fill_color=BLACK, fill_opacity=1)
    sprites = VGroup(screen)
    if enemy:
        sprites.add(Rectangle(width=0.14, height=0.6, stroke_width=0, fill_color=ORANGE,
                              fill_opacity=1).shift(LEFT * 1.2 + UP * 0.4))
    if player:
        sprites.add(Rectangle(width=0.14, height=0.6, stroke_width=0, fill_color=GREEN,
                              fill_opacity=1).shift(RIGHT * 1.2 + DOWN * 0.3))
    sprites.add(Square(0.14, stroke_width=0, fill_color=WHITE, fill_opacity=1).shift(RIGHT * ball_x))
    return sprites


class PreprocessingPipeline(Scene):
    def construct(self):
        title = label("Atari Preprocessing Pipeline", 40, weight=BOLD).to_edge(UP, buff=0.3)
        self.progress = VGroup(*[label(f"{i}. {s}", 20, GREY) for i, s in enumerate(STEPS, 1)])
        self.progress.arrange(RIGHT, buff=0.6).to_edge(DOWN, buff=0.3)
        self.play(Write(title), FadeIn(self.progress))

        scenes = [(0, self.skip), (0, self.flicker), (1, self.gray), (2, self.resize), (3, self.stack)]
        for i, step in scenes:
            self.play(*[p.animate.set_color(YELLOW if j == i else GREY)
                        for j, p in enumerate(self.progress)], run_time=0.4)
            content = step()
            self.wait(2)
            self.play(FadeOut(content), run_time=0.6)

    def show(self, *mobjects):
        """Reveal mobjects one at a time and return them grouped."""
        for m in mobjects:
            self.play(FadeIn(m, shift=RIGHT * 0.2), run_time=0.6)
        return Group(*mobjects)

    def skip(self):
        frames = VGroup(*[box(str(n), ORANGE if (n - 1) % 4 >= 2 else GREY, 0.52, 0.6, 16)
                          for n in range(1, 21)]).arrange(RIGHT, buff=0.1).shift(UP * 1.2)
        groups = [frames[i:i + 4] for i in range(0, 20, 4)]
        note = label("1 action → 4 env frames: rewards summed, max of the last 2 fixes flickering",
                     22, YELLOW).shift(DOWN * 2)
        self.play(FadeIn(frames), FadeIn(note))
        content = Group(frames, note)

        for i, (group, name) in enumerate(zip(groups, "ABCDE")):
            action = f"a(t-{4 - i})" if i < 4 else "a(t)"
            brace = Brace(group, UP)
            top = label(action, 18).next_to(brace, UP, buff=0.1)
            image = box(name, BLUE, 0.9, 0.9, 26).next_to(group[2:], DOWN, buff=1.0)
            arrows = VGroup(*[Arrow(f.get_bottom(), image.get_top(), buff=0.05, color=ORANGE,
                                    stroke_width=3) for f in group[2:]])
            formula = label(f"max({4 * i + 3}, {4 * i + 4})", 16, GREY).next_to(image, DOWN)
            # slow for the first action, faster once the pattern is clear
            speed = 1.0 if i == 0 else 0.4
            self.play(GrowFromCenter(brace), FadeIn(top), run_time=speed)
            self.play(*[GrowArrow(a) for a in arrows], run_time=speed)
            self.play(FadeIn(image), FadeIn(formula), run_time=speed)
            content.add(brace, top, arrows, image, formula)
        return content

    def flicker(self):
        prev = pong_frame(player=True, ball_x=-0.3).shift(LEFT * 4.8)
        last = pong_frame(enemy=True, ball_x=0.1).shift(LEFT * 1.4)
        result = pong_frame(player=True, enemy=True, ball_x=0.1).shift(RIGHT * 4.3)
        # max keeps every bright pixel, so a moving ball shows up twice
        result.add(Square(0.14, stroke_width=0, fill_color=WHITE, fill_opacity=1)
                   .move_to(result[0].get_center() + LEFT * 0.3))
        op = label("max fixes\nflickering", 24, YELLOW).move_to(RIGHT * 1.4 + UP * 0.6)
        op_arrow = Arrow(RIGHT * 0.3, RIGHT * 2.6, buff=0, color=YELLOW)
        names = VGroup(*[label(t, 18).next_to(f, DOWN) for t, f in
                         [("frame t-1: no enemy", prev), ("frame t: no player", last),
                          ("pixel-wise max", result)]])
        note = label("Illustrative: Atari Pong itself barely flickers "
                     "(Space Invaders and Ms. Pac-Man do)", 18, GREY).shift(DOWN * 2.3)
        return self.show(VGroup(prev, names[0]), VGroup(last, names[1]),
                         VGroup(op_arrow, op), VGroup(result, names[2]), note)

    def gray(self):
        rgb = VGroup(*[box(c, col, 1.2, 1.2, 26) for c, col in
                       [("R", RED), ("G", GREEN), ("B", BLUE)]]).arrange(RIGHT, buff=0.15)
        rgb.shift(LEFT * 3.5)
        out = box("Gray", GREY, 1.8, 1.8, 26).shift(RIGHT * 3.5)
        note = label("mean over channels → uint8", 24, YELLOW).shift(UP * 1.7)
        shapes = VGroup(label("210×160×3").next_to(rgb, DOWN),
                        label("210×160×1").next_to(out, DOWN))
        return self.show(VGroup(rgb, shapes[0]), note, arrow(rgb, out), VGroup(out, shapes[1]))

    def resize(self):
        big = box("210×160×1\n(HWC)", WHITE, 2.1, 2.7).shift(LEFT * 4.5)
        small = box("84×84×1\n(HWC)", WHITE, 1.7, 1.7)
        chw = box("1×84×84\n(CHW)", GREEN, 1.7, 1.7).shift(RIGHT * 4.5)
        a, b = arrow(big, small), arrow(small, chw)
        names = VGroup(label("resize", color=YELLOW).next_to(a, UP),
                       label("transpose(2,0,1)", color=YELLOW).next_to(b, UP))
        note = label("79% fewer pixels", 24, GREEN).shift(DOWN * 2)
        return self.show(big, VGroup(a, names[0]), small, VGroup(b, names[1]), chw, note)

    def stack(self):
        images = VGroup(*[box(n, BLUE, 1.2, 1.2, 30) for n in "ABCDE"])
        images.arrange(RIGHT, buff=0.5).shift(UP * 0.8)
        formulas = VGroup(*[label(f"max({4 * i + 3},{4 * i + 4})", 16, GREY).next_to(im, DOWN)
                            for i, im in enumerate(images)])
        window = SurroundingRectangle(images[:4], color=PURPLE, buff=0.18, stroke_width=6)
        state = label("state = [A, B, C, D]", 28, PURPLE).shift(DOWN * 1.2)
        self.play(FadeIn(images[:4]), FadeIn(formulas[:4]))
        self.play(Create(window), FadeIn(state))
        self.wait()
        self.play(FadeIn(images[4], shift=LEFT), FadeIn(formulas[4]))

        next_state = label("next_state = [B, C, D, E]", 28, BLUE).move_to(state)
        self.play(window.animate.move_to(images[1:]).set_color(BLUE),
                  ReplacementTransform(state, next_state),
                  images[0].animate.set_opacity(0.2), formulas[0].animate.set_opacity(0.2),
                  run_time=1.5)
        note = label("Drop the oldest, push the newest. Shape: 4×84×84", 22, GREEN).shift(DOWN * 2)
        self.play(FadeIn(note))
        return Group(images, formulas, window, next_state, note)
