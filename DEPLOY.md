# 🚀 Deployment Guide

This guide covers deploying PaperFeeder for daily automated execution using GitHub Actions, or running it on your own server.

---

## 📋 Table of Contents

- [Deployment Options](#deployment-options)
- [Option 1: GitHub Actions (Recommended)](#option-1-github-actions-recommended)
- [Option 2: Cron Job (Server)](#option-2-cron-job-server)
- [Option 3: Docker](#option-3-docker)
- [Configuration Best Practices](#configuration-best-practices)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Deployment Options

| Option | Pros | Cons | Best For |
|--------|------|------|----------|
| **GitHub Actions** | Free, automated, no server needed | 6-hour runtime limit | Most users |
| **Cron Job** | Full control, no limits | Requires server | Power users |
| **Docker** | Portable, reproducible | Requires container knowledge | Teams |

---

## Option 1: GitHub Actions (Recommended)

### Step 1: Fork the Repository

1. Go to https://github.com/gaoxin492/PaperFeeder
2. Click "Fork" in the top-right corner

### Step 2: Set Up Secrets

Go to your forked repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**

Add the following secrets:

```
LLM_API_KEY              # Your main LLM API key (required)
LLM_BASE_URL             # e.g., https://api.openai.com/v1
LLM_MODEL                # e.g., gpt-4o-mini

LLM_FILTER_API_KEY       # Filter LLM key (optional, can reuse LLM_API_KEY)
LLM_FILTER_BASE_URL      # e.g., https://api.openai.com/v1
LLM_FILTER_MODEL         # e.g., gpt-4o-mini

TAVILY_API_KEY           # Tavily search API (optional but recommended)

RESEND_API_KEY           # Email delivery (optional)
EMAIL_FROM               # e.g., papers@resend.dev
EMAIL_TO                 # Your email address
```

Optional repository **Variables** tune runner-local extraction and synthesis without changing code:

```text
SYNTHESIS_MODE=structured
PAPER_EXTRACTION_MODE=markdown
PAPER_EVIDENCE_CHARS=18000
SYNTHESIS_AGGREGATE_CHARS=180000
EXTRACTION_QUALITY_THRESHOLD=70
TEX_SOURCE_ENABLED=false
SYNTHESIS_TIMEOUT_SEC=240
SYNTHESIS_RETRIES=2
SYNTHESIS_STREAMING=true
ADAPTIVE_COMPACTION_MAX_TOKENS=4096
SYNTHESIS_MAX_OUTPUT_TOKENS=16384
```

### Step 3: Enable GitHub Actions

1. Go to **Actions** tab in your repo
2. Click "I understand my workflows, go ahead and enable them"

### Step 4: Configure Schedule

Edit `.github/workflows/daily-digest.yml`:

```yaml
name: Daily Paper Digest

on:
  schedule:
    # Trial 04:23 Beijing time; send when report generation completes
    - cron: '23 4 * * *'
      timezone: 'Asia/Shanghai'
  workflow_dispatch:  # Allow manual trigger

jobs:
  fetch-and-summarize:
    runs-on: ubuntu-latest
    timeout-minutes: 60
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Run PaperFeeder
        env:
          LLM_API_KEY: ${{ secrets.LLM_API_KEY }}
          LLM_BASE_URL: ${{ secrets.LLM_BASE_URL }}
          LLM_MODEL: ${{ secrets.LLM_MODEL }}
          LLM_FILTER_API_KEY: ${{ secrets.LLM_FILTER_API_KEY }}
          LLM_FILTER_BASE_URL: ${{ secrets.LLM_FILTER_BASE_URL }}
          LLM_FILTER_MODEL: ${{ secrets.LLM_FILTER_MODEL }}
          TAVILY_API_KEY: ${{ secrets.TAVILY_API_KEY }}
          RESEND_API_KEY: ${{ secrets.RESEND_API_KEY }}
          EMAIL_FROM: ${{ secrets.EMAIL_FROM }}
          EMAIL_TO: ${{ secrets.EMAIL_TO }}
        run: |
          python main.py
      
      - name: Upload report (if email fails)
        if: failure()
        uses: actions/upload-artifact@v3
        with:
          name: paper-digest
          path: report_preview.html
```

### Step 5: Test

Click **Actions** → **Daily Paper Digest** → **Run workflow** to test manually.

### Schedule Options

```yaml
# Daily at 8 AM UTC
- cron: '0 8 * * *'

# Weekdays only at 9 AM UTC
- cron: '0 9 * * 1-5'

# Twice daily (8 AM and 8 PM UTC)
- cron: '0 8,20 * * *'

# Weekly on Monday at 9 AM UTC
- cron: '0 9 * * 1'
```

Convert your timezone: https://crontab.guru/

---

## Option 2: Cron Job (Server)

### Step 1: Clone Repository

```bash
ssh your-server
cd /opt
git clone https://github.com/gaoxin492/PaperFeeder.git
cd PaperFeeder
```

### Step 2: Set Up Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 3: Configure Environment

Create `.env` file:

```bash
cat > .env << 'EOF'
# LLM Settings
LLM_API_KEY=sk-xxxxx
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini

LLM_FILTER_API_KEY=sk-xxxxx
LLM_FILTER_BASE_URL=https://api.openai.com/v1
LLM_FILTER_MODEL=gpt-4o-mini

# Research
TAVILY_API_KEY=tvly-xxxxx

# Email
RESEND_API_KEY=re-xxxxx
EMAIL_FROM=papers@resend.dev
EMAIL_TO=your@email.com
EOF

chmod 600 .env
```

### Step 4: Create Run Script

```bash
cat > run_paperfeeder.sh << 'EOF'
#!/bin/bash
cd /opt/PaperFeeder
source venv/bin/activate
source .env
python main.py >> logs/paperfeeder.log 2>&1
EOF

chmod +x run_paperfeeder.sh
mkdir -p logs
```

### Step 5: Set Up Cron

```bash
crontab -e
```

Add:

```cron
# Daily at 8 AM
0 8 * * * /opt/PaperFeeder/run_paperfeeder.sh

# Or with full path
0 8 * * * cd /opt/PaperFeeder && /opt/PaperFeeder/venv/bin/python main.py >> logs/paperfeeder.log 2>&1
```

### Step 6: Test

```bash
./run_paperfeeder.sh
tail -f logs/paperfeeder.log
```

### Log Rotation (Optional)

```bash
cat > /etc/logrotate.d/paperfeeder << 'EOF'
/opt/PaperFeeder/logs/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
}
EOF
```

---

## Option 3: Docker

### Step 1: Create Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Run
CMD ["python", "main.py"]
```

### Step 2: Create docker-compose.yml

```yaml
version: '3.8'

services:
  paperfeeder:
    build: .
    env_file: .env
    volumes:
      - ./config.yaml:/app/config.yaml
      - ./manual_papers.json:/app/manual_papers.json
      - ./logs:/app/logs
    restart: unless-stopped
```

### Step 3: Build and Run

```bash
# Build
docker-compose build

# Test run
docker-compose run --rm paperfeeder python main.py --dry-run

# Run in background
docker-compose up -d
```

### Step 4: Schedule with Cron

```bash
# In host crontab
0 8 * * * cd /opt/PaperFeeder && docker-compose run --rm paperfeeder
```

Or use a scheduler container like [ofelia](https://github.com/mcuadros/ofelia).

---

## 📝 Configuration Best Practices

### 1. API Key Management

**DO:**
- Use environment variables or GitHub Secrets
- Use `.env` file locally (add to `.gitignore`)
- Rotate keys periodically

**DON'T:**
- Commit API keys to Git
- Share keys in public channels
- Use same key for dev and prod

### Email Delivery

Daily generation is triggered at 04:23 Asia/Shanghai as a trial targeting arrival around
11:00. Daily and manual runs send through Resend immediately after generation.
Dry runs never call Resend. The runner does not wait, and requests omit `scheduled_at`.
Arrival time depends on GitHub scheduling, generation time, and email delivery; 11:00 is
not a guaranteed or configured delivery time.

The September 26, 2026 audit checked all 13 September 14-26 scheduled runs. They used
the same `9d38f72` revision, 09:03 trigger, and Sonnet/high synthesis settings. All 13
normal digests were delivered, but Resend accepted them at 13:46-14:12. In the latest
seven days (September 20-26), the median submission was 14:07:32; the median delay
before run creation was 299.1 minutes, followed by about five minutes of processing.
Matching Monday-Saturday across the two weeks, submissions shifted later by an average
6.5 minutes; mean processing time changed by only 0.04 minutes. The previous estimate
that moving 07:13 to 09:03 would preserve scheduling delay and yield 11:00 delivery
did not hold.

The September 27-30 trial used 07:47. All four normal digests were delivered, with
Resend submissions at 10:04-10:55, averaging about 35 minutes before the 11:00 target.
Updating the offline Gaussian-process model to 23 normal immediate digests across five
trigger times selected 07:56 using model-averaged noisy expected improvement, with
equal penalties for early and late submission. The model includes uncertainty shared
within each historical period and averages over alternative priors. Trigger time and
calendar period remain confounded, so this is an experimental choice, not a calibrated
arrival prediction. Do not treat scheduler delay as constant across trigger times.

On December 13 and 14, the 07:56 schedule produced runs at 19:00 and 19:48 Beijing
time. Both submitted email within six minutes of run creation. Starting December 15,
2026, try 04:23 using the native GitHub Actions schedule. Review the first three runs
for scheduling delay, processing time, and delivery status. Resend
`created_at` measures request acceptance, not the recipient's exact inbox time. The
trial does not revert automatically or create a monitoring task. A local commit must
be pushed to the default branch to affect Actions.

Resend scheduled delivery was removed after controlled tests reproduced domain-verification
failures for both `paperfeeder@resend.dev` and `onboarding@resend.dev`, while their immediate
counterparts were delivered. The former workflow `delivery_mode` input, `--delivery-mode`
CLI option, and delivery mode/time settings have been removed. Remove `email_delivery_mode`
and `email_delivery_time` from custom YAML files.

Logs include the Resend email ID and distinguish API acceptance from inbox delivery.
Use that ID to check `sent`, `delivered`, or `failed` in the dashboard. Failure notifications
are also immediate. Seen-memory advances only after Resend accepts the request; a later
provider-side failure does not automatically reverse it. D1 feedback reports are published
before sending as before. No additional secrets or scheduler are required.

### 2. Cost Optimization

Daily generation is scheduled for 04:23 Asia/Shanghai, with immediate Resend delivery.
The default paper count passed to synthesis is 8, with up to 18,000 evidence characters
per paper. Coarse filtering still selects up to 20 candidates; enrichment and fine-ranking
costs are not reduced by this limit. A manual `max_papers=10` workflow input allows a
dry-run audit of the ninth/tenth ranked papers against Opus editorial choices. The optional
`MAX_PAPERS` repository variable overrides the configured default on scheduled runs.

Model trials use repository variable `LLM_MODEL`, which takes precedence over the existing
`LLM_MODEL` secret. The September 13-15, 2026 trial uses `anthropic/claude-sonnet-5` with
`SYNTHESIS_REASONING_EFFORT=high`. Remove these two variables to restore the previous
secret-configured model and configured/provider effort. The three-day window is for review;
there is no automatic model reversion. Filtering credentials and the DeepSeek filter model
are independent of this synthesis-model override.

```bash
# Use cheap model for filtering (called 2x per paper)
LLM_FILTER_MODEL=gpt-4o-mini

# Use the primary model for one holistic final synthesis call
LLM_MODEL=anthropic/claude-opus-5

# Limit papers to save costs
# In config.yaml:
max_papers: 3  # Only summarize top 3
synthesis_aggregate_chars: 180000
paper_evidence_chars: 24000
synthesis_reasoning_effort: ""  # Optional: low|medium|high|xhigh|max
```

Structured synthesis writes `artifacts/llm_usage_<run_id>.json` with provider-reported
request totals. Empty effort preserves the provider default; manual Actions runs can
override it with the `reasoning_effort` workflow input.

Main-body evidence selection defaults to `section_balanced`. Optional repository variables
`PAPER_EVIDENCE_SELECTION_MODE`, `MAIN_BODY_FALLBACK_PAGES`, `SECTION_ROLE_WEIGHTS`
(`35,40,15,10`), `SECTION_BASELINE_CHARS` (`600`), and `SECTION_RESIDUAL_CAP` (`0.5`)
control it. Body-boundary uncertainty falls back to ten available PDF pages and is disclosed
to synthesis; unknown section titles retain eligibility. Review the `selection` fields in
`extraction_quality_*.json` alongside `llm_usage_*.json` before tuning budgets. Use
`PAPER_EVIDENCE_SELECTION_MODE=head_tail` for rollback without changing durable state.

`RELATED_WORK_MAX_CHARS` defaults to `900`: oversized bodies share this cap across
recognized Related Work and its confirmed subsections. It applies before baseline/residual
allocation, leaving freed capacity for other sections. Short bodies that fit are unchanged.
Selection diagnostics expose `related_work_candidate_chars` and `related_work_retained_chars`;
these are character counts for the selected candidate region, not provider token usage.

### 3. Rate Limiting

```yaml
# In config.yaml
llm_filter_threshold: 10  # Only use LLM filter if >10 papers
```

### 4. Monitoring

```bash
# Add to run script
if [ $? -ne 0 ]; then
  echo "PaperFeeder failed" | mail -s "Alert" admin@example.com
fi

# Or use external monitoring
curl -m 10 --retry 3 https://hc-ping.com/your-uuid
```

---

## 🔧 Troubleshooting

### GitHub Actions Fails

**Symptom**: Workflow shows red X

**Check**:
1. Go to Actions tab → Click failed workflow
2. Check logs for error messages
3. Common issues:
   - Missing secrets
   - Invalid API keys
   - Timeout (increase `timeout-minutes`)

**Fix**:
```bash
# Test locally first
python main.py --dry-run

# Check secrets are set correctly
# Settings → Secrets → Check all required secrets exist
```

### Email Not Sending

**Symptom**: Script succeeds but no email

**Check**:
```bash
# Test email configuration
python -c "
from emailer import ResendEmailer
import asyncio
import os

async def test():
    emailer = ResendEmailer(
        api_key=os.getenv('RESEND_API_KEY'),
        from_email=os.getenv('EMAIL_FROM', 'papers@resend.dev')
    )
    result = await emailer.send(
        to=os.getenv('EMAIL_TO'),
        subject='Test Email',
        html_content='<h1>Test</h1>'
    )
    print('Success!' if result else 'Failed')

asyncio.run(test())
"
```

**Fix**:
- Verify `RESEND_API_KEY` is correct
- Use `papers@resend.dev` as `EMAIL_FROM`
- Check spam folder
- Or use `--dry-run` to save to file

### Tavily API 401 Error

**Symptom**: `Unauthorized: missing or invalid API key`

**Fix**:
```bash
# Option 1: Get Tavily API key from https://tavily.com
export TAVILY_API_KEY=tvly-xxxxx

# Option 2: Run without Tavily (uses mock data)
unset TAVILY_API_KEY
python main.py --dry-run
```

### Out of Memory

**Symptom**: Process killed or hangs

**Fix**:
```yaml
# In config.yaml, reduce batch sizes
llm_filter_threshold: 10  # Process fewer papers
max_papers: 3  # Summarize fewer papers

# Limit runner-local extraction and holistic context
pdf_max_pages: 10
paper_evidence_chars: 16000
synthesis_aggregate_chars: 120000
```

### arXiv Timeout

**Symptom**: `Timeout on attempt 1/3`

**Fix**:
```bash
# arXiv API can be slow (10-60s), be patient
# Or reduce categories in config.yaml:
arxiv_categories:
  - cs.LG  # Just one category for faster queries
```

---

## 🔒 Security Checklist

- [ ] All API keys stored as secrets (not in code)
- [ ] `.env` file in `.gitignore`
- [ ] GitHub repo is private (if using GitHub Actions)
- [ ] Email credentials not exposed in logs
- [ ] Regular key rotation schedule
- [ ] Monitoring enabled for failures

---

## 📊 Performance Tips

### Speed Up Execution

1. **Reduce arXiv categories**:
   ```yaml
   arxiv_categories:
     - cs.LG  # Just one instead of 5
   ```

2. **Disable PDF processing**:
   ```yaml
   extract_fulltext: false
   ```

3. **Use local LLM**:
   ```bash
   # Install Ollama
   export LLM_BASE_URL=http://localhost:11434/v1
   export LLM_MODEL=llama3
   ```

### Reduce Costs

1. **Use cheaper models**:
   ```bash
   LLM_FILTER_MODEL=gpt-4o-mini  # $0.15/1M tokens
   LLM_MODEL=gpt-4o-mini          # Same model for both
   ```

2. **Limit papers**:
   ```yaml
   max_papers: 3  # Only top 3
   ```

3. **Disable Tavily**:
   ```bash
   # Free tier: 1000 searches/month
   # If you exceed, unset TAVILY_API_KEY
   ```

---

## 🆘 Support

- **GitHub Issues**: https://github.com/gaoxin492/PaperFeeder/issues
- **Discussions**: https://github.com/gaoxin492/PaperFeeder/discussions
- **Email**: Check repo for contact info

---

## 📚 Additional Resources

- [GitHub Actions Documentation](https://docs.github.com/en/actions)
- [Cron Expression Generator](https://crontab.guru/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [Resend Documentation](https://resend.com/docs)
- [Tavily Documentation](https://docs.tavily.com/)

---

**🎉 Happy Deploying!**

Once deployed, you'll receive daily paper digests automatically. Adjust `config.yaml` to tune filtering and research interests to your liking.
