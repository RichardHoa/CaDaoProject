from app.search_engine import SearchEngine, syllables

ENTRIES = [
    {"poem": "Lá khô còn dính trên cành", "meaning": "Người già vẫn còn gắn bó với cuộc đời.", "category": "(CA DAO)", "keywords": "Tuổi già"},
    {"poem": "Hữu duyên thiên lý năng tương ngộ, vô duyên đối diện bất tương phùng", "meaning": "Có duyên thì dù xa ngàn dặm cũng gặp nhau, không có duyên thì gặp mặt cũng không thành.", "category": "(TỤC NGỮ)", "keywords": "Duyên phận"},
    {"poem": "Đi cho biết đó biết đây, ở nhà với mẹ biết ngày nào khôn", "meaning": "Khuyên người trẻ đi xa để học hỏi và trưởng thành.", "category": "(CA DAO)", "keywords": "Học hỏi"},
    {"poem": "Yêu nhau mấy núi cũng trèo, mấy sông cũng lội mấy đèo cũng qua", "meaning": "Tình yêu giúp con người vượt qua mọi khó khăn.", "category": "(CA DAO)", "keywords": "Tình yêu"},
    {"poem": "Thương nhau lắm, cắn nhau đau", "meaning": "Yêu nhau nhiều thì càng dễ giận hờn, ghen tuông và làm tổn thương nhau.", "category": "(TỤC NGỮ)", "keywords": "Tình yêu"},
    {"poem": "Thuận vợ thuận chồng tát biển Đông cũng cạn", "meaning": "Vợ chồng đồng lòng thì việc khó mấy cũng làm được.", "category": "(TỤC NGỮ)", "keywords": "Vợ chồng"},
    {"poem": "Có công mài sắt có ngày nên kim", "meaning": "Kiên trì bền bỉ thì sẽ thành công.", "category": "(TỤC NGỮ)", "keywords": "Kiên trì"},
    {"poem": "Lá lành đùm lá rách", "meaning": "Người khá giả giúp đỡ người khó khăn.", "category": "(TỤC NGỮ)", "keywords": "Đùm bọc"},
    {"poem": "Còn duyên kén cá chọn canh", "meaning": "Khi còn trẻ đẹp thì kén chọn người yêu.", "category": "(CA DAO)", "keywords": "Duyên phận"},
]

DENSE_LABEL = "Khớp theo ý nghĩa"
DENSE_RANKING = [(6, DENSE_LABEL), (5, DENSE_LABEL), (3, DENSE_LABEL), (8, DENSE_LABEL), (7, DENSE_LABEL), (2, DENSE_LABEL), (1, DENSE_LABEL), (0, DENSE_LABEL), (4, DENSE_LABEL)]


class FakeDense:
    """Ranks Entries in a fixed order regardless of the query, so lexical and fuzzy sources must do the work."""

    def __init__(self, ranking=DENSE_RANKING):
        self.ranking = ranking

    def __call__(self, query, n):
        return self.ranking[:n]


class FakeKeywords:
    def __init__(self, keywords=()):
        self.keywords = list(keywords)

    def __call__(self, query):
        return self.keywords


def constant_reranker(pairs):
    """Scores every pair the same, so results keep the order retrieval and fusion gave them."""
    return [1.0] * len(pairs)


def overlap_reranker(pairs):
    """Share of the query's syllables that appear in the document."""
    scores = []
    for query, document in pairs:
        query_sylls = set(syllables(query))
        scores.append(len(query_sylls & set(syllables(document))) / max(len(query_sylls), 1))
    return scores


def make_engine(dense_ranking=DENSE_RANKING, keywords=(), reranker=constant_reranker):
    return SearchEngine(ENTRIES, FakeDense(dense_ranking), FakeKeywords(keywords), reranker)


def entry_texts(results):
    return [r.entry["poem"] for r in results]


def test_exact_quote_comes_first():
    results = make_engine().search("Hữu duyên thiên lý năng tương ngộ")
    assert entry_texts(results)[0] == ENTRIES[1]["poem"]


def test_partial_quote_comes_first():
    results = make_engine().search("lá khô còn dính")
    assert entry_texts(results)[0] == ENTRIES[0]["poem"]


def test_typo_still_finds_the_intended_entry():
    results = make_engine().search("lá dô còn dính trên")
    assert entry_texts(results)[0] == ENTRIES[0]["poem"]


def test_input_without_diacritics_finds_the_entry():
    results = make_engine().search("la kho con dinh tren canh")
    assert entry_texts(results)[0] == ENTRIES[0]["poem"]


def test_d_without_stroke_matches_đ():
    results = make_engine().search("di cho biet do biet day")
    assert entry_texts(results)[0] == ENTRIES[2]["poem"]


def test_topic_mentioned_only_in_the_explanation_is_found():
    dense_without_target = [hit for hit in DENSE_RANKING if hit[0] != 4]
    results = make_engine(dense_without_target).search("ghen tuông")
    found = {r.entry["poem"]: r.label for r in results}
    assert found[ENTRIES[4]["poem"]] == "Khớp theo ý nghĩa"


def test_category_filter_keeps_results_that_exist_under_all():
    engine = make_engine()
    assert engine.search("xyz", k=2)  # top of the ranking is TỤC NGỮ only
    for category in ("(CA DAO)", "ca dao"):
        results = engine.search("xyz", category=category, k=2)
        assert entry_texts(results) == [ENTRIES[3]["poem"], ENTRIES[8]["poem"]]


def test_all_category_means_no_filter():
    engine = make_engine()
    assert entry_texts(engine.search("xyz", category="All")) == entry_texts(engine.search("xyz"))


def test_k_limits_the_result_count():
    assert len(make_engine().search("xyz", k=3)) == 3


def test_label_comes_from_the_list_where_the_entry_ranked_best():
    results = make_engine().search("Hữu duyên thiên lý năng tương ngộ")
    labels = {r.entry["poem"]: r.label for r in results}
    assert labels[ENTRIES[1]["poem"]] == "Khớp theo lời thơ"  # 1st in text, 7th in dense
    assert labels[ENTRIES[6]["poem"]] == "Khớp theo ý nghĩa"  # found by dense only


def test_dense_entries_keep_their_own_label():
    ranking = [(0, "Khớp theo từ khóa"), (1, "Khớp theo lời thơ")]
    results = make_engine(ranking).search("xyz")
    assert [(r.entry["poem"], r.label) for r in results] == [
        (ENTRIES[0]["poem"], "Khớp theo từ khóa"),
        (ENTRIES[1]["poem"], "Khớp theo lời thơ"),
    ]


def test_near_quote_inside_a_line_is_labelled_as_fuzzy():
    results = make_engine().search("huong nha")
    labels = {r.entry["poem"]: r.label for r in results}
    assert labels[ENTRIES[4]["poem"]] == "Gần giống lời thơ"


def test_fuzzy_matching_is_skipped_for_one_syllable_queries():
    results = make_engine().search("huong")
    assert "Gần giống lời thơ" not in {r.label for r in results}


def test_results_are_ordered_by_reranker_score():
    results = make_engine(reranker=overlap_reranker).search("khó khăn")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert set(entry_texts(results)[:2]) == {ENTRIES[3]["poem"], ENTRIES[7]["poem"]}
    assert entry_texts(results)[2] == ENTRIES[5]["poem"]


def test_entries_below_the_cut_off_are_dropped():
    results = make_engine(reranker=overlap_reranker).search("khó khăn")
    assert ENTRIES[6]["poem"] not in entry_texts(results)  # first in dense, no word in common


def test_weak_matches_become_at_most_five_suggestions():
    results = make_engine(reranker=lambda pairs: [0.01] * len(pairs)).search("xyz")
    assert len(results) == 5
    assert all(r.label.endswith(" (gợi ý)") for r in results)


def test_entry_found_only_through_a_keyword_is_labelled_with_it():
    dense_without_target = [hit for hit in DENSE_RANKING if hit[0] != 6]
    results = make_engine(dense_without_target, keywords=[("Kiên trì", 0.9)]).search("xyz")
    labels = {r.entry["poem"]: r.label for r in results}
    assert labels[ENTRIES[6]["poem"]] == "Khớp từ khóa: Kiên trì"


def test_keyword_similarity_alone_does_not_outrank_a_text_match():
    dense_without_keyword_entries = [hit for hit in DENSE_RANKING if hit[0] not in (3, 4)]
    results = make_engine(
        dense_without_keyword_entries, keywords=[("Tình yêu", 0.95)]
    ).search("Có công mài sắt")
    texts = entry_texts(results)
    assert texts[0] == ENTRIES[6]["poem"]
    assert texts.index(ENTRIES[6]["poem"]) < texts.index(ENTRIES[3]["poem"])
    assert texts.index(ENTRIES[6]["poem"]) < texts.index(ENTRIES[4]["poem"])


def test_keyword_similarity_alone_does_not_outrank_the_top_meaning_match():
    dense_without_keyword_entries = [hit for hit in DENSE_RANKING if hit[0] not in (1, 8)]
    results = make_engine(dense_without_keyword_entries, keywords=[("Duyên phận", 0.95)]).search("xyz")
    assert entry_texts(results)[0] == ENTRIES[6]["poem"]  # first in dense, carries no keyword


def test_only_the_top_three_keywords_are_used():
    dense_without_target = [hit for hit in DENSE_RANKING if hit[0] != 7]
    keywords = [("Tuổi già", 0.9), ("Học hỏi", 0.8), ("Vợ chồng", 0.7), ("Đùm bọc", 0.6)]
    results = make_engine(dense_without_target, keywords=keywords).search("xyz")
    assert ENTRIES[7]["poem"] not in entry_texts(results)


def test_k_also_limits_suggestions():
    results = make_engine(reranker=lambda pairs: [0.01] * len(pairs)).search("xyz", k=3)
    assert len(results) == 3


def test_k_can_return_up_to_100_entries():
    many = [
        {"poem": f"Trăng tròn đêm thứ {i}", "meaning": "Trăng sáng.", "category": "(CA DAO)", "keywords": "Trăng"}
        for i in range(120)
    ]
    engine = SearchEngine(many, FakeDense([(i, DENSE_LABEL) for i in range(120)]), FakeKeywords(), constant_reranker)

    assert len(engine.search("trăng tròn", k=100)) == 100
