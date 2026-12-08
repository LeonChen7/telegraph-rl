from telegraph.data import group_by_context, load_demo, sample_tasks
from telegraph.metrics import best_f1, count_words, f1_score, normalize, telegram_stats


def test_count_words():
    assert count_words("1969 NASA Apollo 11: 1st moon landing.") == 7
    assert count_words("Armstrong+Aldrin walked; Collins stayed.") == 5
    assert count_words("1969/NASA/Apollo/landing") == 4
    assert count_words("$1,250.50 paid") == 2
    assert count_words("Zürich") == 1
    assert count_words("ten-hour day") == 3
    assert count_words("") == 0


def test_glued_words_are_cheap():
    # the documented hole: gluing words saves budget
    assert count_words("ArmstrongAldrinlandedEagle") == 1


def test_f1():
    assert f1_score("Neil Armstrong", "neil armstrong.") == 1.0
    assert f1_score("Buzz Aldrin", "Neil Armstrong") == 0.0
    assert f1_score("", "Neil Armstrong") == 0.0
    assert f1_score("", "") == 1.0
    assert abs(f1_score("the Armstrong", "Neil Armstrong") - 2 / 3) < 1e-9
    assert abs(f1_score("In 1969.", "1969") - 2 / 3) < 1e-9
    assert f1_score("armstrong armstrong armstrong", "neil armstrong") == 0.4
    assert best_f1("Ostervik", ["the quarry at Ostervik", "Ostervik"]) == 1.0
    assert normalize("The  Quick, brown fox!") == "quick brown fox"


def test_group_by_context():
    rows = [
        {"context": "A", "question": "q1", "answers": {"text": ["x"]}},
        {"context": "B", "question": "q2", "answers": {"text": ["y"]}},
        {"context": "A", "question": "q3", "answers": {"text": ["z", "z", "w"]}},
    ]
    out = group_by_context(rows)
    assert [p.context for p in out] == ["A", "B"]
    assert len(out[0].qas) == 2
    assert out[0].qas[1].answers == ["z", "w"]          # deduplicated, order kept


def test_demo_set_is_consistent():
    passages = load_demo()
    assert len(passages) == 10
    for p in passages:
        assert len(p.qas) >= 4
        for b, t in p.meta["reference"].items():
            assert count_words(t) <= int(b)
        for qa in p.qas:
            assert any(a.lower() in p.context.lower() for a in qa.answers)


def test_sample_tasks_deterministic():
    import random

    ps = load_demo()
    a = sample_tasks(ps, [12, 20], 5, random.Random(3))
    b = sample_tasks(ps, [12, 20], 5, random.Random(3))
    assert [(p.id, x) for p, x in a] == [(p.id, x) for p, x in b]


def test_telegram_stats():
    s = telegram_stats("The cat sat on the mat")
    assert s["words"] == 6 and s["stopword_rate"] == 0.5
    assert telegram_stats("")["words"] == 0
