async function analyzeFraud() {
  const amount = parseFloat(document.getElementById("amount").value);
  const time = parseInt(document.getElementById("time").value);
  const merchant = document.getElementById("merchant").value;
  const daysLast = parseInt(document.getElementById("days-last").value);
  const distance = parseFloat(document.getElementById("distance").value);
  const txCount = parseInt(document.getElementById("tx-count").value);

  // Validate inputs
  if (isNaN(amount) || isNaN(time) || !merchant || isNaN(daysLast) || isNaN(distance) || isNaN(txCount)) {
    alert("❌ Please fill all fields!");
    return;
  }

  if (amount < 0 || time < 0 || time > 23 || daysLast < 0 || distance < 0 || txCount < 0) {
    alert("❌ Please enter valid values!");
    return;
  }

  try {
    // Show loading state
    const btn = event.target;
    btn.disabled = true;
    btn.textContent = "🔄 Analyzing...";

    // Call Flask API
    const response = await fetch('http://localhost:5000/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        amount: amount,
        time: time,
        merchant: merchant,
        days: daysLast,
        distance: distance,
        count: txCount
      })
    });

    btn.disabled = false;
    btn.textContent = "🔍 Analyze Transaction";

    if (!response.ok) {
      const error = await response.json();
      alert(`❌ Error: ${error.error}`);
      return;
    }

    const result = await response.json();
    renderResults(result, amount, time, merchant);

  } catch (error) {
    console.error('Error:', error);
    alert(`❌ Connection Error: ${error.message}\n\nMake sure Flask server is running on port 5000!`);
    event.target.disabled = false;
    event.target.textContent = "🔍 Analyze Transaction";
  }
}

function renderResults(result, amount, time, merchant) {
  const isFraud = result.prediction === 'FRAUD';
  const bannerClass = isFraud ? "fraud-banner" : "legitimate-banner";
  const bannerText = isFraud ? "🚨 POTENTIAL FRAUD DETECTED" : "✅ TRANSACTION APPEARS LEGITIMATE";

  document.getElementById("prediction-banner").className = bannerClass;
  document.getElementById("prediction-banner").textContent = bannerText;

  document.getElementById("risk-score").textContent = result.fraud_probability.toFixed(2) + "%";
  document.getElementById("confidence").textContent = result.confidence.toFixed(2) + "%";
  document.getElementById("prediction-label").textContent = result.prediction;
  document.getElementById("prediction-label").style.color = isFraud ? "var(--color-danger)" : "var(--color-success)";
  document.getElementById("action-label").textContent = isFraud ? "BLOCK" : "APPROVE";
  document.getElementById("action-label").style.color = isFraud ? "var(--color-danger)" : "var(--color-success)";

  document.getElementById("risk-fill").style.width = result.fraud_probability + "%";
  document.getElementById("risk-fill").textContent = result.fraud_probability.toFixed(1) + "%";

  // Model predictions
  document.getElementById("analysis-rf").textContent = result.rf_prob.toFixed(2) + "%";
  document.getElementById("analysis-gb").textContent = result.gb_prob.toFixed(2) + "%";
  document.getElementById("analysis-lr").textContent = result.lr_prob.toFixed(2) + "%";
  document.getElementById("analysis-ensemble").textContent = result.fraud_probability.toFixed(2) + "%";

  // Recommendation
  let recommendation = "";
  if (isFraud) {
    recommendation = "🚨 BLOCK transaction immediately. Contact cardholder to verify. Multiple fraud indicators detected. Review account for suspicious activity.";
  } else {
    recommendation = "✅ APPROVE transaction. Low fraud risk. All indicators within normal parameters. Transaction can proceed safely.";
  }
  document.getElementById("recommendation").textContent = recommendation;

  document.getElementById("result-card").classList.add("active");
}
