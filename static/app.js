const stem = document.getElementById("stemming");
const lemma = document.getElementById("lemmatize");
const tokenize = document.getElementById("tokenize");
const stopwords = document.getElementById("remove_stopwords");
const chunkMethod = document.getElementById("chunk_method");
const semanticThreshold = document.getElementById("semantic_threshold");
const summaryLanguage = document.getElementById("summary_language");
const queryInput = document.getElementById("query");
const runEvaluation = document.getElementById("run_evaluation");
const evaluationFields = document.getElementById("evaluation_fields");
const translationLanguageCheckboxes = document.querySelectorAll(
  'input[name="translation_languages"]'
);

function enforceTokenize() {
  if (stopwords.checked || stem.checked || lemma.checked) {
    tokenize.checked = true;
  }
}

function enforceMutual() {
  if (stem.checked) {
    lemma.checked = false;
  }
  if (lemma.checked) {
    stem.checked = false;
  }
}

function toggleSemantic() {
  const isSemantic = chunkMethod.value === "semantic";
  semanticThreshold.disabled = !isSemantic;
  semanticThreshold.style.opacity = isSemantic ? "1" : "0.5";
}

function syncTranslationChoices() {
  if (!summaryLanguage || !translationLanguageCheckboxes.length) {
    return;
  }

  translationLanguageCheckboxes.forEach((checkbox) => {
    const isPrimary = checkbox.value === summaryLanguage.value;
    checkbox.disabled = isPrimary;
    if (isPrimary) {
      checkbox.checked = false;
    }
    const pill = checkbox.closest(".language-pill");
    if (pill) {
      pill.style.opacity = isPrimary ? "0.45" : "1";
    }
  });
}

function toggleEvaluationFields() {
  if (!runEvaluation || !evaluationFields) {
    return;
  }

  const enabled = runEvaluation.checked;
  evaluationFields.style.display = enabled ? "grid" : "none";
  evaluationFields.style.opacity = enabled ? "1" : "0.5";

  if (queryInput) {
    queryInput.required = false;
  }
}

if (stem && lemma) {
  stem.addEventListener("change", () => {
    enforceMutual();
    enforceTokenize();
  });
  lemma.addEventListener("change", () => {
    enforceMutual();
    enforceTokenize();
  });
}

if (tokenize && stopwords) {
  stopwords.addEventListener("change", enforceTokenize);
}

if (chunkMethod && semanticThreshold) {
  chunkMethod.addEventListener("change", toggleSemantic);
  toggleSemantic();
}

if (summaryLanguage && translationLanguageCheckboxes.length) {
  summaryLanguage.addEventListener("change", syncTranslationChoices);
  syncTranslationChoices();
}

if (runEvaluation && evaluationFields) {
  runEvaluation.addEventListener("change", toggleEvaluationFields);
  toggleEvaluationFields();
}
