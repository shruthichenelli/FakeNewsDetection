function checkNews() {
    const text = document.getElementById("newsInput").value;

    if (text.trim() === "") {
        document.getElementById("result").innerHTML = "Please enter news text!";
        return;
    }

    fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ text: text })
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").innerHTML =
            data.result + " (Confidence: " + data.confidence + "%)";
    })
    .catch(() => {
        document.getElementById("result").innerHTML = "Error connecting to server!";
    });
}
