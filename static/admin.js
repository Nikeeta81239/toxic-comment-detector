// admin.js - Admin dashboard
document.addEventListener("DOMContentLoaded", function() {
    const logsContainer = document.querySelector(".logs");

    function scrollToBottom() {
        logsContainer.scrollTop = logsContainer.scrollHeight;
    }
    scrollToBottom();

    setInterval(() => {
        fetch("/admin")
            .then(response => response.text())
            .then(data => {
                const parser = new DOMParser();
                const doc = parser.parseFromString(data, "text/html");
                const newLogs = doc.querySelector(".logs");
                if (newLogs) {
                    logsContainer.innerHTML = newLogs.innerHTML;
                    scrollToBottom();
                }
            })
            .catch(err => console.error("Error refreshing logs:", err));
    }, 10000);

    const searchBox = document.createElement("input");
    searchBox.setAttribute("placeholder", "Search logs...");
    searchBox.style.width = "95%";
    searchBox.style.marginBottom = "10px";
    logsContainer.parentNode.insertBefore(searchBox, logsContainer);

    searchBox.addEventListener("input", function() {
        const filter = searchBox.value.toLowerCase();
        const logItems = logsContainer.querySelectorAll("p");
        logItems.forEach(p => {
            p.style.display = p.textContent.toLowerCase().includes(filter) ? "" : "none";
        });
    });
});
