"""voice/commands.py: the plain-word answer, its pattern and its decoding; and what the
listening filter makes of a stack command. No model.

After tests/test_commands.py of the project listening_and_seeing, commit
1777151, written for this workshop's words: stack, red, green, new, stop,
none.
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from franka_capx_sam3.voice import commands  # noqa: E402
from franka_capx_sam3.voice.continuous import AudioWindow, CommandFilter  # noqa: E402

ANSWERS = ('new', 'stop', 'none', 'stack red', 'stack green', 'stack red green', 'stack green red')
NO_ANSWERS = ('', 'stack', 'stack red red', 'stack green green', 'stack blue', 'stack red blue',
              'stack red green red', 'stack  red', 'stack red ', ' stop', 'Stop', 'stop now', 'new scene',
              'new_scene', 'red green', 'green', 'stack cubes', 'stack red cube', 'pick red cube', 'unknown')


class AnswerWordsTest(unittest.TestCase):
    def test_each_answer_decodes_to_its_call(self):
        self.assertEqual(commands.parse('stop'), ('stop', '', ''))
        self.assertEqual(commands.parse('new'), ('new_scene', '', ''))
        self.assertEqual(commands.parse('none'), ('unknown', '', ''))
        # The cube that is moved comes first, the cube it is put on second: both orders.
        self.assertEqual(commands.parse('stack red green'), ('stack', 'red', 'green'))
        self.assertEqual(commands.parse('stack green red'), ('stack', 'green', 'red'))
        # The sentence so far names only the cube to move.
        self.assertEqual(commands.parse('stack red'), ('stack', 'red', ''))
        self.assertEqual(commands.parse('stack green'), ('stack', 'green', ''))

    def test_the_pattern_gemma_is_held_to_and_the_decoder_agree_on_every_answer_and_on_what_is_none(self):
        allowed = re.compile(commands.PATTERN)
        for words in ANSWERS:
            with self.subTest(words=words):
                self.assertTrue(allowed.match(words))
                self.assertIsNotNone(commands.parse(words))
        self.assertEqual(len({commands.parse(words) for words in ANSWERS}), len(ANSWERS))
        for words in NO_ANSWERS:
            with self.subTest(words=words):
                self.assertIsNone(allowed.match(words))
                self.assertIsNone(commands.parse(words))

    def test_the_same_cube_twice_is_no_answer(self):
        allowed = re.compile(commands.PATTERN)
        for cube in commands.CUBES:
            words = 'stack %s %s' % (cube, cube)
            self.assertIsNone(allowed.match(words))
            self.assertIsNone(commands.parse(words))
            self.assertIsNone(commands.call_so_far('"%s"' % words))

    def test_a_stack_command_without_the_cube_to_put_it_on_is_not_complete(self):
        self.assertTrue(commands.complete(('stack', 'red', 'green')))
        self.assertTrue(commands.complete(('stack', 'green', 'red')))
        self.assertFalse(commands.complete(('stack', 'red', '')))
        self.assertFalse(commands.complete(('stack', 'green', '')))
        for call in (('stop', '', ''), ('new_scene', '', ''), ('unknown', '', '')):
            self.assertTrue(commands.complete(call))

    def test_a_command_without_parameters_is_settled_by_its_word_and_a_stack_command_by_the_closing_quote(self):
        self.assertIsNone(commands.call_so_far(''))
        self.assertIsNone(commands.call_so_far('"'))
        self.assertEqual(commands.call_so_far('"stop'), ('stop', '', ''))
        self.assertEqual(commands.call_so_far('"stop"'), ('stop', '', ''))
        self.assertEqual(commands.call_so_far('"new'), ('new_scene', '', ''))
        self.assertEqual(commands.call_so_far('"none'), ('unknown', '', ''))
        # Until the closing quote the second cube can still follow.
        for unfinished in ('"stack', '"stack red', '"stack red green', '"stack green red'):
            self.assertIsNone(commands.call_so_far(unfinished), unfinished)
        self.assertEqual(commands.call_so_far('"stack red"'), ('stack', 'red', ''))
        self.assertEqual(commands.call_so_far('"stack red green"'), ('stack', 'red', 'green'))
        self.assertEqual(commands.call_so_far('"stack green red"'), ('stack', 'green', 'red'))
        # No JSON string, or other words in it.
        self.assertIsNone(commands.call_so_far('stop'))
        self.assertIsNone(commands.call_so_far('"halt"'))
        # No answer is the beginning of another: the first word settles a command without parameters.
        answers = [*commands.SIMPLE, commands.NONE]
        self.assertEqual([(a, b) for a in answers for b in answers + [commands.STACK_WORD]
                          if a != b and b.startswith(a)], [])

    def test_a_call_is_written_for_a_person(self):
        self.assertEqual(commands.readable(('stack', 'red', 'green')), 'stack(cube: red, on: green)')
        self.assertEqual(commands.readable(('stack', 'green', '')), 'stack(cube: green)')
        self.assertEqual(commands.readable(('stop', '', '')), 'stop()')
        self.assertEqual(commands.readable(('new_scene', '', '')), 'new_scene()')

    def test_the_request_holds_the_answer_to_the_pattern_and_the_instructions_name_every_answer(self):
        self.assertEqual(commands.response_format(), {'type': 'json_schema', 'json_schema': {
            'name': 'command', 'schema': {'type': 'string', 'pattern': commands.PATTERN}}})
        for words in ANSWERS:
            self.assertIn('"%s"' % words, commands.PROMPT)


def window(start, end, cut=False):
    return AudioWindow('w', b'', 16000, start, end, cut)


class StackInTheListeningFilterTest(unittest.TestCase):
    """The filter as gemma_robot_voice.listen makes it: no command is confirmed by a second
    answer, and the stack command may wait for the rest of its sentence."""

    def setUp(self):
        self.calls = CommandFilter(confirm=(), extend=(commands.STACK,))

    def test_half_a_sentence_is_held_back_and_the_whole_sentence_is_delivered_in_its_place(self):
        half, whole = ('stack', 'red', ''), ('stack', 'red', 'green')
        # "stack the red cube", and the speaker went on after this window's cut.
        self.assertEqual(self.calls.judge(half, window(0.0, 1.8, cut=True)), 'waiting')
        self.assertEqual(self.calls.waiting_since(), 0.0)
        # The next window is asked about from the first one's start; its answer is the whole sentence.
        self.assertIsNone(self.calls.released_by(whole))
        self.assertEqual(self.calls.judge(whole, window(0.0, 3.6)), 'command')
        self.assertIsNone(self.calls.waiting_since())
        self.assertEqual(self.calls.judge(whole, window(1.0, 4.0)), 'repeat')  # and it is delivered once

    def test_half_a_sentence_that_went_on_as_other_talk_is_handed_out_and_is_not_complete(self):
        half, cut = ('stack', 'green', ''), window(0.0, 1.5, cut=True)
        self.assertEqual(self.calls.judge(half, cut), 'waiting')
        released = self.calls.released_by(('unknown', '', ''))
        self.assertEqual(released, (half, cut))
        self.assertFalse(commands.complete(released[0]))  # whoever receives it refuses it

    def test_half_a_sentence_after_which_nobody_went_on_is_delivered_at_once_and_is_not_complete(self):
        half = ('stack', 'red', '')
        self.assertEqual(self.calls.judge(half, window(0, 3)), 'command')  # the window was not cut
        self.assertFalse(commands.complete(half))

    def test_a_whole_stack_command_is_delivered_at_once_also_from_a_cut_window(self):
        self.assertEqual(self.calls.judge(('stack', 'green', 'red'), window(0, 2, cut=True)), 'command')
        self.assertIsNone(self.calls.waiting_since())

    def test_the_other_order_is_a_command_of_its_own_once_the_windows_no_longer_overlap(self):
        self.assertEqual(self.calls.judge(('stack', 'red', 'green'), window(0, 3)), 'command')
        # From a window that overlaps the delivering one it is taken for what is left of the same sentence.
        self.assertEqual(self.calls.judge(('stack', 'green', 'red'), window(1, 4)), 'repeat')
        self.assertEqual(self.calls.judge(('stack', 'green', 'red'), window(3, 6)), 'command')

    def test_stop_is_delivered_every_time_and_a_new_scene_once_per_sentence(self):
        stop, new = ('stop', '', ''), ('new_scene', '', '')
        self.assertEqual(self.calls.judge(stop, window(0, 3)), 'command')
        self.assertEqual(self.calls.judge(stop, window(1, 4)), 'command')
        self.assertEqual(self.calls.judge(new, window(4, 7)), 'command')
        self.assertEqual(self.calls.judge(new, window(5, 8)), 'repeat')
        self.assertEqual(self.calls.judge(('unknown', '', ''), window(6, 9)), 'none')


if __name__ == '__main__':
    unittest.main()
