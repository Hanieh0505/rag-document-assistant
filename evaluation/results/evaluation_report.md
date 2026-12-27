# Evaluation report

- Question sets: questions.json, questions_2.json, holdout_questions.json (124 questions, 86 answerable, 38 unanswerable)
- Documents: 6 (46 passages)
- Search model: `BAAI/bge-small-en-v1.5`
- Reranker: `Xenova/ms-marco-MiniLM-L-6-v2`
- Answer writer: `local`
- Created: 2026-12-27T11:15:38+00:00

`dev` questions were used for tuning. `holdout` questions were written separately, without access to the code, and were not used for tuning. The `holdout` column is the fairer number.

## Results

| Metric | All | dev | holdout |
|---|---|---|---|
| Correct behaviour (right answer or right abstention) | 74.2% | 79.7% | 66.0% |
| Retrieval hit rate, first result | 87.2% | 90.4% | 82.3% |
| Retrieval hit rate, top 3 | 94.2% | 98.1% | 88.2% |
| All expected passages retrieved | 96.5% | 100.0% | 91.2% |
| Expected passages cited | 73.8% | 82.7% | 60.3% |
| Citation coverage (statements with a citation) | 100.0% | 100.0% | 100.0% |
| Statement support (automatic check) | 100.0% | 100.0% | 100.0% |
| Expected answer points found | 70.9% | 81.7% | 54.4% |
| Fully correct answers | 69.8% | 80.8% | 52.9% |
| Wrong abstention on answerable questions (lower is better) | 23.3% | 15.4% | 35.3% |
| Correct abstention on unanswerable questions | 84.2% | 77.3% | 93.8% |

## Results by question type

| Type | Questions | Correct behaviour | Hit rate, top 3 |
|---|---|---|---|
| answerable | 25 | 96.0% | 100.0% |
| paraphrased | 26 | 23.1% | 80.8% |
| exact term | 18 | 94.4% | 100.0% |
| multi document | 17 | 76.5% | 100.0% |
| unanswerable | 38 | 84.2% | n/a |

## Search method comparison

| Method | Hit rate, first result | Hit rate, top 3 |
|---|---|---|
| keyword | 72.1% | 83.7% |
| semantic | 83.7% | 94.2% |
| hybrid | 87.2% | 94.2% |

## Questions with a wrong result

- **Q12** (dev, paraphrased): I typed the wrong password too many times and now I cannot get in. How long until it opens again?  
  Abstained: No passage covers this word or a close match: wrong.
- **Q13** (dev, paraphrased): In which country do you physically keep our information?  
  Abstained: No passage was relevant enough to support an answer.
- **Q14** (dev, paraphrased): What happens if my credit card is declined?  
  Abstained: No passage was relevant enough to support an answer.
- **Q32** (dev, multi document): What uptime does Growth have, and how many agents can it include?  
  Answered: Quillhaven commits to 99.9% monthly uptime for the Growth plan and 99.95% monthly uptime for the Scale plan. Add-on: Voice; Price: $12 per agent per month; Available on: Growth, Scale New support agents complete 5 days of training before they answer customers.
- **Q43** (dev, unanswerable): What is the phone number of the emergency line?  
  Answered: Scale customers can also call the emergency line at any hour for a severity 1 incident.
- **Q44** (dev, unanswerable): Which bank does Quillhaven use for transfers?  
  Answered: Annual plans can be paid by card or bank transfer. Invoices for bank transfer are due within 21 days.
- **H08** (dev, paraphrased): The guy who set up our account quit last month and nobody else is in charge of it now. How do we get it switched to me?  
  Abstained: No passage covers this word or a close match: guy.
- **H09** (dev, paraphrased): Can two of my night shift people just use the same username so we only pay for one seat?  
  Abstained: No passage was relevant enough to support an answer.
- **H10** (dev, paraphrased): I got the email to set a new password this morning but the link is dead now, how long do those last?  
  Abstained: No passage covers this word or a close match: dead.
- **H11** (dev, paraphrased): Someone on my team resigned. When do their logins get switched off?  
  Abstained: No passage covers this word or a close match: resigned.
- **H12** (dev, paraphrased): if your service is down for ages do we get something knocked off the bill?  
  Abstained: No passage was relevant enough to support an answer.
- **H17** (dev, multi document): How much storage comes with Scale, and can we have our data kept outside Germany?  
  Answered: Customer data is stored in Frankfurt, Germany by default.
- **H22** (dev, unanswerable): Which company carries out your yearly penetration test?  
  Answered: An independent company performs a penetration test every year in March.
- **H24** (dev, unanswerable): What do calls cost per minute with the Voice add-on?  
  Answered: Add-on: Voice; Price: $12 per agent per month; Available on: Growth, Scale
- **H26** (dev, unanswerable): How do I merge two tickets from the same customer?  
  Answered: Customers can export tickets as CSV or JSON at any time before the retention period ends.
- **R05** (holdout, answerable): What do we get with the guided setup service?  
  Answered: The optional guided setup costs $1,200 as a one-time fee.
- **R10** (holdout, paraphrased): My test period ran out a few days ago and I haven't bought anything yet. Is all my stuff already gone?  
  Abstained: No passage was relevant enough to support an answer.
- **R11** (holdout, paraphrased): do i have to hand over my credit card details just to try it out?  
  Abstained: No passage covers this word or a close match: hand.
- **R12** (holdout, paraphrased): We signed up with the German servers but head office now wants everything moved to Canada. Can you switch us over?  
  Abstained: No document mentions: German.
- **R13** (holdout, paraphrased): I'm an admin on our account but I can't find a way to end our subscription. Am I missing something?  
  Abstained: No passage covers this word or a close match: i'm.
- **R14** (holdout, paraphrased): If we go up to a bigger package halfway through the month, do we have to pay something extra right then?  
  Abstained: No passage was relevant enough to support an answer.
- **R15** (holdout, paraphrased): I can't see any of my stats on my phone, where are they?  
  Abstained: No passage was relevant enough to support an answer.
- **R16** (holdout, paraphrased): Can I force everybody on my team to confirm their login with a second step?  
  Abstained: No passage covers this word or a close match: force.
- **R17** (holdout, paraphrased): A customer wants to give us her Visa number over chat so we can note it down in her case. Is that ok?  
  Abstained: No document mentions: Visa.
- **R18** (holdout, paraphrased): I'm starting on the helpdesk next month. Is anybody going to look over what I write to customers in the beginning?  
  Abstained: No passage was relevant enough to support an answer.
- **R19** (holdout, paraphrased): One of our guys sent a mass mailing to people who never asked for it. It's the first time we've broken your rules, what will you do to us?  
  Abstained: No passage was relevant enough to support an answer.
- **R20** (holdout, paraphrased): If I stop my month-to-month plan today, am I locked out straight away?  
  Abstained: No passage covers this word or a close match: today.
- **R21** (holdout, paraphrased): we're on your smallest package and something is broken, how long before anyone writes back?  
  Abstained: No passage was relevant enough to support an answer.
- **R26** (holdout, exact term): Can Starter accounts use SAML?  
  Answered: Single sign-on through SAML 2.0 is available on the Scale plan.
- **R32** (holdout, multi document): Can we pay for an annual plan by bank transfer, and would we get part of the money back if we quit after six months?  
  Answered: Annual plans can be paid by card or bank transfer.
- **R33** (holdout, multi document): Is there a cap on the number of agents on Scale, and can Scale customers reach someone at night when everything is down?  
  Answered: Volume discounts apply to annual Scale contracts: 8% from 100 agents and 15% from 250 agents.
- **R35** (holdout, unanswerable): After how many minutes of inactivity does Quillhaven Desk log me out?  
  Answered: It unlocks automatically after 20 minutes, or an administrator can unlock it immediately from Settings > Team. The reset link is valid for 45 minutes.

## Limitations

- The question set is small, so one question changes a group result by several percentage points.
- The demo documents and questions were written by an AI assistant, not by real users, whose questions are messier.
- The local writer quotes the documents word for word, so a high support score is expected. It shows that quotes and citations match, not that the best passage was chosen.
- Statement support is checked by comparing words and numbers. It does not understand meaning.
- Answer correctness is checked by searching for expected wording, not by human review.
