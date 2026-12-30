(function () {
  function initQuizzes() {
    document.querySelectorAll('[data-quiz]').forEach(function (container) {
      const questions = container.querySelectorAll('.quiz-q');
      const scoreEl = container.querySelector('.quiz-score');
      let answered = 0;
      let correct = 0;

      function updateScore() {
        if (!scoreEl) return;
        scoreEl.textContent = 'Score: ' + correct + ' / ' + questions.length +
          (answered === questions.length ? ' — recall check complete.' : ' answered (' + answered + ' of ' + questions.length + ')');
      }

      questions.forEach(function (qEl) {
        const answerIdx = Number(qEl.dataset.answer);
        const explanation = qEl.dataset.explanation || '';
        const buttons = qEl.querySelectorAll('.quiz-opt');
        const feedback = qEl.querySelector('.quiz-feedback');

        buttons.forEach(function (btn, idx) {
          btn.addEventListener('click', function () {
            if (qEl.dataset.done === '1') return;
            qEl.dataset.done = '1';
            answered += 1;

            buttons.forEach(function (b) { b.disabled = true; });
            if (idx === answerIdx) {
              correct += 1;
              btn.classList.add('correct');
              feedback.textContent = 'Correct. ' + explanation;
            } else {
              btn.classList.add('wrong');
              buttons[answerIdx].classList.add('correct');
              feedback.textContent = 'Not quite. ' + explanation;
            }
            updateScore();
          });
        });
      });

      updateScore();
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initQuizzes);
  } else {
    initQuizzes();
  }
})();
