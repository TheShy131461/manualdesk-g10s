"""Re-score the archived combined run without a model, network or third-party packages."""
import json
from statistics import mean
from bench import HERE, grade, sha

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

def main():
    seal = read("combined_v2.seal.json")
    for name in ("combined_v2.json", "bench.py", "holdout.json", "expanded_v1.json"):
        if sha(HERE / name) != seal[name]:
            raise ValueError(f"基准文件已变更：{name}")
    cases = read("combined_v2.json")
    assert cases == read("holdout.json") + read("expanded_v1.json")
    cards = {k: {"pages": v} for k, v in read("source_pages.json").items()}
    scores = read("final_scores.json")
    for arm, answers in read("answers.json").items():
        scenario_scores = []
        for case in cases:
            turns = []
            for i, turn in enumerate(case["turns"], 1):
                key = f"{case['id']}.{i}"
                answer = answers[key]
                result = grade(turn, answer, cards)
                assert turn["q"] == answer["question"] and result["score"] == answer["score"], (arm,key)
                turns.append(result["score"])
            scenario_scores.append(mean(turns))
        score = round(mean(scenario_scores), 2)
        perfect = scenario_scores.count(100)
        assert len(answers) == 67 and len(scenario_scores) == 54
        assert (score, perfect) == (scores[arm]["score"], scores[arm]["perfect"])
        print(f"{arm:16s} {score:6.2f}   满分场景 {perfect}/54")

if __name__ == "__main__":
    main()
