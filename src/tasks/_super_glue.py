"""Classification correctness for the canonical MeZO label-word targets."""


def classification_accuracy(solution_str, ground_truth):
    """Return 1 for the gold label and 0 for every other complete response.

    MeZO compares the predicted discrete class with the gold class. Here the
    complete generated label word is decoded by stripping outer whitespace and
    ignoring case. Explanations, unknown labels and wrong valid labels score zero;
    there is no separate format bonus, substring matching or partial credit.
    """
    target = ground_truth["reference_text"]
    labels = ground_truth["accepted_responses"]
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Classification targets require a nonempty reference_text.")
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError("Classification targets require declared label words.")
    gold = target.strip().casefold()
    accepted = {str(label).strip().casefold() for label in labels}
    if gold not in accepted:
        raise ValueError("The gold label is not one of the declared class labels.")
    return float(str(solution_str).strip().casefold() == gold)
