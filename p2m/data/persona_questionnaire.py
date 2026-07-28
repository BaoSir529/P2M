from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuestionnaireItem:
    item_id: int
    trait: str
    reverse: bool
    text: str


# Donnellan et al.'s 20-item Mini-IPIP.  The item pool and scoring keys are
# public domain; wording is converted to an observer/third-person target.
MINI_IPIP_ITEMS = (
    QuestionnaireItem(1, "extraversion", False, "Is the life of the party."),
    QuestionnaireItem(2, "agreeableness", False, "Sympathizes with others' feelings."),
    QuestionnaireItem(3, "conscientiousness", False, "Gets chores done right away."),
    QuestionnaireItem(4, "neuroticism", False, "Has frequent mood swings."),
    QuestionnaireItem(5, "openness", False, "Has a vivid imagination."),
    QuestionnaireItem(6, "extraversion", True, "Does not talk a lot."),
    QuestionnaireItem(7, "agreeableness", True, "Is not interested in other people's problems."),
    QuestionnaireItem(8, "conscientiousness", True, "Often forgets to put things back in their proper place."),
    QuestionnaireItem(9, "neuroticism", True, "Is relaxed most of the time."),
    QuestionnaireItem(10, "openness", True, "Is not interested in abstract ideas."),
    QuestionnaireItem(11, "extraversion", False, "Talks to many different people at parties."),
    QuestionnaireItem(12, "agreeableness", False, "Feels others' emotions."),
    QuestionnaireItem(13, "conscientiousness", False, "Likes order."),
    QuestionnaireItem(14, "neuroticism", False, "Gets upset easily."),
    QuestionnaireItem(15, "openness", True, "Has difficulty understanding abstract ideas."),
    QuestionnaireItem(16, "extraversion", True, "Keeps in the background."),
    QuestionnaireItem(17, "agreeableness", True, "Is not really interested in others."),
    QuestionnaireItem(18, "conscientiousness", True, "Makes a mess of things."),
    QuestionnaireItem(19, "neuroticism", True, "Seldom feels blue."),
    QuestionnaireItem(20, "openness", True, "Does not have a good imagination."),
)


PERSONA_ROSTER = {
    "meld": ("chandler", "joey", "monica", "phoebe", "rachel", "ross"),
    "iemocap": tuple(
        f"Ses{session:02d}{gender}"
        for session in range(1, 6)
        for gender in ("F", "M")
    ),
}


QUESTIONNAIRE_SOURCES = (
    "https://ipip.ori.org/MiniIPIPKey.htm",
    "https://ipip.ori.org/Third-Person-Items.htm",
    "https://ipip.ori.org/newScoringInstructions.htm",
)
