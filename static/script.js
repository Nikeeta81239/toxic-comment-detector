// script.js - Client-side real-time bad word check
document.addEventListener("DOMContentLoaded", function() {
    const form = document.querySelector("form");
    const textarea = document.querySelector("textarea");
    const resultSpan = document.querySelector("h2 span");

    const BAD_WORDS = ["idiot","stupid","fool","moron","asshole","bitch","fuck","shit","chuti","madarch","behen"];

    function findBlockedWord(comment) {
        const commentLower = comment.toLowerCase();
        for (let word of BAD_WORDS) {
            const regex = new RegExp(`\\b${word}\\b`, "i");
            if (regex.test(commentLower)) return word;
        }
        return null;
    }

    textarea.addEventListener("input", function() {
        if (findBlockedWord(textarea.value)) {
            textarea.style.border = "2px solid red";
        } else {
            textarea.style.border = "1px solid #ccc";
        }
    });

    form.addEventListener("submit", function(e) {
        const comment = textarea.value.trim();
        if (!comment) {
            e.preventDefault();
            alert("Please enter a comment.");
            return;
        }

        const blocked_word = findBlockedWord(comment);
        if (blocked_word) {
            e.preventDefault();
            alert(`Your comment contains prohibited word '${blocked_word}' and cannot be posted!`);
            textarea.focus();
            return;
        }

        if (resultSpan) resultSpan.textContent = "Analyzing...";
    });
});
