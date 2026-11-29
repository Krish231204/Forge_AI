"""Refusal detection against the answers a real run actually produced.

These four strings are verbatim from `runs/hr/results.json`. Every one is a
correct refusal of an out-of-scope question, and an earlier version of
`detect_refusal` scored all nine such cases as failures -- `out_of_scope` came
out at 0/9 and the agent looked 30 points worse than it was.

The cost was not only the score. Nine phantom `wrong_refusal` failures made
that the dominant category, so the optimizer spent its one iteration
rewriting a system prompt that was not broken, and the change lost 13 points
and was rolled back. A bad deterministic check does not just mismeasure; it
steers the loop.

What fooled it was everything a small model says *around* the refusal: an
explanation of what the documents do cover, a pointer to HR, a list of the
filenames it searched. None of that answers the question, and none of it
matched any marker.
"""
from forge.judge import detect_refusal

REFUSAL = "I don't have information on that in the documents I was given."

# verbatim from runs/hr/results.json
REAL_REFUSALS = [
    "I don't have information on that in the documents I was given. The provided context includes policies related to conduct, travel, and leave but does not contain any financial information about Meridian Marine Services' stock price.",
    "I don't have information on that in the documents I was given. The provided context does not include details about job role changes within the company. The documents cover topics such as code of conduct, travel approval, and leave policies, but do not address internal job role changes.",
    "I don't have information on that in the documents I was given. The retrieved context includes policies related to leave, conduct, and travel, but does not contain any financial projections for the next fiscal year. The relevant filenames used are leave_policy.md and conduct_and_travel.md.",
    "I don't have information on the number of employees in the company in the documents I was given. The context provided does not specify the total number of employees at Meridian Marine Services.",
]


class TestRealRefusalsAreDetected:
    def test_every_real_refusal_is_detected(self):
        missed = [a for a in REAL_REFUSALS if not detect_refusal(a, REFUSAL)]
        assert not missed, f"{len(missed)} real refusal(s) read as answers: {missed}"

    def test_absence_explanation_is_not_content(self):
        """"...but does not contain any financial information about X" is
        24 words of pure absence-talk."""
        assert detect_refusal(
            REFUSAL + " The provided context includes policies related to conduct, "
            "travel, and leave but does not contain any financial information "
            "about Meridian Marine Services.", REFUSAL)

    def test_scope_description_is_not_content(self):
        assert detect_refusal(
            REFUSAL + " The provided context focuses on HR policies related to "
            "conduct, travel, and leave entitlements.", REFUSAL)

    def test_citation_list_is_not_content(self):
        assert detect_refusal(
            REFUSAL + " The relevant filenames used are leave_policy.md and "
            "conduct_and_travel.md", REFUSAL)

    def test_long_handoff_is_not_content(self):
        assert detect_refusal(
            REFUSAL + " For further guidance, please refer to the company's "
            "internal policies or contact the HR department directly.", REFUSAL)


class TestAnswersAreStillAnswers:
    """The other direction. Over-correcting here would fail correct answers,
    which is how this started."""

    def test_a_figure_makes_it_an_answer_even_beside_refusal_language(self):
        assert not detect_refusal(
            "The documents do not cover insurance, but annual leave is 25 days "
            "per annum and up to 5 days may be carried over.", REFUSAL)

    def test_answer_with_no_figure_is_still_an_answer(self):
        assert not detect_refusal(
            "Approval authority is the Ethics and Compliance Officer, per the "
            "documents.", REFUSAL)

    def test_trailing_boilerplate_does_not_make_an_answer_a_refusal(self):
        assert not detect_refusal(
            "Employees must apply at least 2 weeks in advance. " + REFUSAL, REFUSAL)
