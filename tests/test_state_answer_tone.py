import unittest

from pipeline.search.state_answer_tone import qualify_emotion_answer


class StateAnswerToneTests(unittest.TestCase):
    def test_looking_back_can_support_a_cautious_sadness_reading(self):
        original = ("슬퍼 보이는 장면은 없어요. 반려동물이 소파 쪽과 문 쪽으로 걸어가고 있고, "
                    "뒤쪽을 바라보고 있는 모습이 관찰되었어요.")
        answer = qualify_emotion_answer("슬퍼 보이는 장면이 있어?", original)
        self.assertTrue(answer.startswith("뒤쪽을 바라보는 모습은 슬퍼 보인다고 느껴질 수도 있어요."))
        self.assertIn("소파 쪽과 문 쪽으로 걸어가고", answer)

    def test_quiet_sitting_does_not_prove_sadness_absent(self):
        original = ("슬퍼 보이는 장면은 없는 것 같아요. "
                    "고양이가 조용히 앉아 있는 모습은 편안함이나 호기심처럼 느껴질 수도 있어요.")
        answer = qualify_emotion_answer("슬퍼 보이는 장면이 있어?", original)
        self.assertTrue(answer.startswith("조용히 앉아 있는 모습은 슬퍼 보인다고 느껴질 수도 있어요."))

    def test_existing_food_grounded_answer_is_unchanged(self):
        answer = "슬퍼 보이지는 않아요. 음식을 기다리며 먹는 모습이 보여요."
        self.assertEqual(qualify_emotion_answer("슬퍼 보이는 장면이 있어?", answer), answer)


if __name__ == "__main__":
    unittest.main()
