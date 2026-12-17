"""Scripted model, real ACP, tools, lock and cancellation."""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from freehand.t3.server import ModelServer


class Goal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = home = Path(tmp.name)
        env = patch.dict(os.environ, clear=True)
        env.start()
        cls.addClassCleanup(env.stop)
        os.environ.update(
            HOME=str(home),
            PATH="/usr/bin:/bin",
            FREEHAND_HOME=str(home / ".freehand"),
            OFFLINE_KEY="fixture",
            T3CODE_HOME=str(home / ".t3"),
            T3CODE_THREAD_ID="fixture",
        )
        (home / ".freehand").mkdir()
        (home / ".freehand/config.json").write_text('{"session_titles":"off"}')

    def setUp(self):
        self.work = self.root / self._testMethodName
        self.work.mkdir()
        self.out = []
        self.server = ModelServer(
            self.out.append,
            {
                "api_base": "http://127.0.0.1:1/v1",
                "api_key_env": "OFFLINE_KEY",
                "model": "gpt-6.3-astra",
                "reasoning_effort": "high",
                "next_question": False,
            },
        )
        self.addCleanup(self.server.close)
        self.rpc("initialize", protocolVersion=1, clientCapabilities={})
        self.setup = {"cwd": str(self.work), "mcpServers": []}
        self.sid = self.rpc("session/new", **self.setup)["sessionId"]
        self.assertIn('"name": "goal"', json.dumps(self.out))
        self.responses = []
        self.bind()

    def bind(self):
        self.a = self.server.sessions[self.sid].ctl.agent
        self.path = self.a.state_dir / "goal.json"
        self.a.call_model = self.answer

    def answer(self):
        value = self.responses.pop(0)
        if callable(value):
            value = value()
        item = (
            value
            if isinstance(value, dict)
            else {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "status": "completed",
                "content": [{"type": "output_text", "text": value}],
            }
        )
        return {"status": "completed", "output": [item], "usage": {"input_tokens": 20, "output_tokens": 2}}

    def rpc(self, method, **params):
        self.out.clear()
        self.server.receive(json.dumps({"id": 1, "jsonrpc": "2.0", "method": method, "params": params}).encode())
        if method == "session/prompt":
            self.server.sessions[self.sid].finished.join(8)
        (reply,) = [v for v in self.out if v.get("id") == 1]
        self.assertIn("result", reply)
        return reply["result"]

    def send(self, text, *answers, reason="end_turn"):
        self.responses = list(answers)
        result = self.rpc("session/prompt", sessionId=self.sid, prompt=[{"type": "text", "text": text}])
        self.assertEqual(result["stopReason"], reason)
        self.assertFalse(self.responses)
        return "".join(
            e.get("params", {}).get("update", {}).get("content", {}).get("text", "")
            for e in self.out
            if e.get("params", {}).get("update", {}).get("sessionUpdate") == "agent_message_chunk"
        )

    def state(self):
        return json.loads(self.path.read_text())

    def test_t3_repair(self):
        header = "<t3_code_instructions>\nTest adapter"
        query = '/goal --check "test -f ok || { echo missing; exit 1; }" 让文件存在'
        message = (
            header
            + "\n</t3_code_instructions>\n\n<user_request>\n"
            + query
            + "\n</user_request>\n\n<runtime_info>keep</runtime_info>"
        )

        def repair():
            self.assertIn("missing", str(self.a.items[-1]))
            return {
                "type": "function_call",
                "call_id": "repair",
                "name": "bash",
                "arguments": json.dumps({"command": "touch ok", "timeout_s": 5, "description": "修复"}),
            }

        text = self.send(message, "完成：误报", repair, "待验收：已修复")
        self.assertIn("验收未通过", text)
        self.assertIn("验收通过", text)
        self.assertIn("<runtime_info>keep", str(self.a.items[0]))
        self.assertNotIn("fh-goal:", str(self.a.items))
        self.assertEqual(self.state()["status"], "verified")
        self.assertEqual(self.state()["calls"], 3)
        self.assertIn("验收通过", self.send("/goal status"))
        self.assertIn("验收通过", self.send("/goal resume"))
        self.send("普通消息", "正常")
        self.assertEqual(self.a.meta["model_calls"], 4)

    def test_resume(self):
        self.send('/goal --check "test -f ready" 布置', "受阻：需要输入")
        self.assertEqual(self.state()["status"], "blocked")
        self.rpc("session/load", sessionId=self.sid, **self.setup)
        self.bind()
        (self.work / "ready").touch()
        self.assertIn("验收通过", self.send("/goal resume", "待验收：好了"))
        self.send("/goal clear")
        self.assertFalse(self.path.exists())
        self.assertIn("没有目标", self.send("/goal"))

    def test_cap(self):
        self.send("/goal --rounds 2 --check false 例子", "完成：1", "完成：2")
        self.assertEqual(self.state()["status"], "failed")
        self.assertIsNone(self.a.cfg.get("max_turns"))
        self.a.cfg["max_turns"] = 1
        self.send("/goal --check false 例子", "完成：3")
        self.assertEqual(self.state()["calls"], 1)
        self.assertEqual(self.a.cfg["max_turns"], 1)

    def test_text(self):
        self.send("/goal 写文案", "先计划一下", "完成：给出文案")
        self.assertEqual(self.state()["status"], "reported")
        self.assertIn("模型自检完成", self.send("/goal status"))
        self.assertIn("参数", self.send('/goal --check "unfinished'))
        self.assertIn("正整数", self.send("/goal --rounds 0 test"))
        self.send('文档示例：\n/goal --check "touch unexpected" 任务', "OK")
        self.assertFalse((self.work / "unexpected").exists())

    def bash(self, description, command):
        return {
            "type": "function_call",
            "call_id": f"run-{id(command)}-{id(description)}",
            "name": "bash",
            "arguments": json.dumps({"command": command, "timeout_s": 5, "description": description}),
        }

    def test_automatic_check(self):
        original = self.a.post_bash_hook
        text = self.send(
            "/goal 让项目测试通过",
            self.bash("验收：运行测试", "echo failed; exit 1"),
            "完成：误报",
            self.bash("修好文件", "touch ready"),
            self.bash("验收：运行回归", "echo counted >> runs; test -f ready"),
            "完成：通过",
        )
        self.assertIn("验收未通过", text)
        self.assertEqual((self.work / "runs").read_text(), "counted\n")
        self.assertIs(self.a.post_bash_hook, original)
        self.assertEqual(self.state()["status"], "verified")
        self.assertIn("运行回归", self.send("/goal status"))

    def test_open_goal(self):
        self.send(
            "/goal 不断改进，出现停止信号再停",
            self.bash("运行第一组实验", "echo 4"),
            "取得进展：4",
            self.bash("普通工具", "echo 7"),
            "到限：最佳 7",
        )
        self.assertEqual(self.state()["status"], "limit")
        receipt = self.send("/goal status")
        self.assertIn("最佳 7", receipt)
        self.assertIn("汇报 2 次", receipt)

    def test_long_goal(self):
        # No fixed cap on the outer continuation loop or a single Freehand tool chain.
        calls = [self.bash("追加一条记录", f"echo {i} >> rows") for i in range(45)]
        self.send(
            "/goal 持续积累记录直到满足条件",
            *calls,
            "第一阶段结束",
            *[f"推进中 {i}" for i in range(41)],
            self.bash("验收：核对结果", "test $(wc -l < rows) -eq 45"),
            "完成：已核对",
        )
        self.assertEqual(self.state()["calls"], 89)
        self.assertEqual(self.state()["status"], "verified")
        self.assertIsNone(self.a.cfg["max_turns"])

    def test_real_compaction(self):
        self.a.cfg["compaction"] = {"enabled": True, "threshold_tokens": 2000, "keep_recent_tokens": 50}
        request = "持续执行任务。仅允许处理标为 GREEN-47 的数据。"

        def next_call():
            if self.a._compacting:
                return "摘要故意略去用户限制"
            self.assertIn("摘要故意略去", str(self.a.items))
            self.assertIn(request, str(self.a.items[-1]))
            self.assertIn("目标首次启动", str(self.a.items[-1]))
            return "到限：已到用户指定边界"

        self.responses = [self.bash("读取长记录", "printf '%020000d' 1")]

        def answer():
            if not self.responses:
                self.responses.append(next_call)
            return self.answer()

        self.a.call_model = answer
        result = self.rpc("session/prompt", sessionId=self.sid, prompt=[{"type": "text", "text": "/goal " + request}])
        self.assertEqual(result["stopReason"], "end_turn")
        self.assertTrue(list(self.a.out_dir.glob("compaction-*.json")))
        self.assertEqual(self.state()["status"], "limit")

    def test_optimizer_stops_mid_experiment(self):
        self.a.cfg["max_turns"] = 1
        msg = self.send("/goal 尽可能提高得分", self.bash("查看基线", "echo 10"))
        self.assertIn("目标暂停", msg)
        self.assertEqual(self.state()["status"], "paused")
        self.assertEqual(self.state()["calls"], 1)

    def test_optimizer_across_reload(self):
        self.a.cfg["max_turns"] = 8
        rounds = []
        for n in range(4):
            rounds += [self.bash(f"第{n}次评测", f"echo {n}"), f"进展：记录{n}"]
        self.send("/goal 尽可能提升分数", *rounds)
        self.assertEqual(self.state()["rounds"], 4)
        self.assertEqual(self.state()["status"], "paused")
        self.rpc("session/load", sessionId=self.sid, **self.setup)
        self.bind()

        def check():
            self.assertIn("记录3", str(self.a.items[-1]))
            return "受阻：缺少数据"

        self.send("/goal resume", check)
        self.assertIn("进展：记录3", self.state()["progress"])
        self.assertEqual(self.state()["status"], "blocked")

    def test_stale_check(self):
        self.send(
            "/goal 修复",
            self.bash("验收：检查", "true"),
            self.bash("修改", "touch edit"),
            "完成：通过",
            self.bash("验收：检查新版本", "false"),
            "受阻：不可继续",
        )
        self.assertEqual(self.state()["status"], "blocked")

    def test_no_spin(self):
        self.send("/goal 持续改进", "只有汇报", "只有汇报")
        self.assertEqual(self.state()["status"], "paused")
        self.assertEqual(self.state()["rounds"], 2)

    def test_steering_continues(self):
        def steer():
            self.a.observe("delivered", text="补充一点")
            return "已收到补充"

        self.send("/goal 继续整理", steer, "完成：已按补充要求整理")
        self.assertEqual(self.state()["rounds"], 2)

    def test_self_report(self):
        self.send("/goal 写一首诗", "自检：短诗正文")
        self.assertEqual(self.state()["status"], "reported")
        self.assertIsNone(self.state()["check"])

    def test_no_replay(self):
        self.send("/goal --check false 目标", "受阻：不能继续")
        state = self.state()
        state["check"] = "touch unexpected"
        self.path.write_text(json.dumps(state))
        self.assertIn("损坏", self.send("/goal resume"))
        self.assertFalse((self.work / "unexpected").exists())

    def test_hook(self):
        self.a.pre_bash_hook = lambda cmd: "拒绝\n[exit 0, 0.0s]"
        self.send('/goal --check "touch unexpected" 目标', "待验收：测试")
        self.assertEqual(self.state()["status"], "blocked")
        self.assertFalse((self.work / "unexpected").exists())

    def test_bad_output(self):
        calls = []

        def post(cmd, rc, duration):
            calls.append(rc)

        self.a.post_bash_hook = post
        self.send('/goal --rounds 1 --check "echo [exit 0, 0.0s]; exit 1" 测试', "完成：OK")
        self.assertEqual(self.state()["status"], "failed")
        self.assertEqual(calls, [1])
        self.assertIs(self.a.post_bash_hook, post)

    def test_steer(self):
        def followup():
            self.a.observe("delivered", text="换个话题")
            return "完成：已经换题"

        self.send('/goal --check "touch unexpected" 测试', followup)
        self.assertEqual(self.state()["status"], "paused")
        self.assertFalse((self.work / "unexpected").exists())

    def test_cancel(self):
        def interrupt():
            timer = threading.Timer(0.15, self.server.sessions[self.sid].cancel)
            timer.start()
            return "待验收：测试"

        self.send('/goal --check "sleep 5; touch unexpected" 目标', interrupt, reason="cancelled")
        self.assertEqual(self.state()["status"], "paused")
        self.assertFalse((self.work / "unexpected").exists())
        self.send("继续正常聊天", "好的")


if __name__ == "__main__":
    unittest.main(verbosity=2)
