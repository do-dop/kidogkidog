import json
import unittest
from unittest.mock import MagicMock, patch

from pipeline.search.state_frame_answer import answer_state_from_frames


class StateFrameAnswerTests(unittest.TestCase):
    def test_selected_video_frames_supply_answer_when_events_are_absent(self):
        frames = [{"video_id": "cat", "frame_id": "cat-1", "s3_key": "frames/cat/1.jpg",
                   "timestamp": 1.0},
                  {"video_id": "cat", "frame_id": "cat-2", "s3_key": "frames/cat/2.jpg",
                   "timestamp": 2.0}]
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps({
            "answer": "고양이가 몸을 낮춘 자세는 슬퍼 보인다고 느껴질 수도 있어요. 고개를 든 모습도 함께 보여요."
        }, ensure_ascii=False)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
             patch("pipeline.storage.vector_store.get_indexed_frames", return_value=frames) as indexed, \
             patch("pipeline.search.color_grounding._image_data", return_value="data:image/jpeg;base64,AA=="), \
             patch("openai.OpenAI", return_value=client):
            result = answer_state_from_frames("슬퍼 보이는 장면이 있어?", "cat", 3, None, None)
        indexed.assert_called_once_with(video_id="cat", recording_date=None, time_range=None)
        self.assertIn("슬퍼 보인다고 느껴질 수도", result["answer"])
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["match_level"], "frame_context")

    def test_no_indexed_frames_does_not_invent_mood(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), \
             patch("pipeline.storage.vector_store.get_indexed_frames", return_value=[]):
            self.assertIsNone(answer_state_from_frames("슬퍼 보여?", "cat", 3, None, None))


if __name__ == "__main__":
    unittest.main()
