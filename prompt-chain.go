// prompt-chain.go
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
)

/*
Prompt-chain (5 stages) using Gemini to analyze the customer's message:

1) Interpret Intent
2) Map to Possible Categories (with confidences)
3) Choose Best Category
4) Extract Additional Details (structured)
5) Generate a Short Response

- Exposes: runPromptChain(query string) []string
- CLI: go run prompt-chain.go -key "<GEMINI_API_KEY>" -q "your customer message"
- No documents generated here (code-only, as requested)
*/

var (
	// Set via flags in main()
	apiKey string
	model  string

	// The only allowed categories
	categories = []string{
		"Account Opening",
		"Billing Issue",
		"Account Access",
		"Transaction Inquiry",
		"Card Services",
		"Account Statement",
		"Loan Inquiry",
		"General Information",
	}
)

// ===== Public API =====

// runPromptChain executes the full 5-stage chain and returns
// five strings: intent, candidate categories, chosen category,
// extracted details JSON, short reply.
func runPromptChain(query string) []string {
	sys := baseSystemPrompt()

	// --- Stage 1: Interpret Intent ---
	var s1 stage1Intent
	p1 := promptIntent(query)
	_ = geminiJSON(sys, p1, &s1)

	intentOut := s1.Intent
	if strings.TrimSpace(intentOut) == "" {
		intentOut = "Customer request / intent not clearly inferred."
	}

	// --- Stage 2: Map to Possible Categories ---
	var s2 stage2Candidates
	p2 := promptMapCategories(query, intentOut)
	_ = geminiJSON(sys, p2, &s2)

	// render candidates -> "Category:confidence" slice
	candPairs := make([]string, 0, len(s2.Candidates))
	for _, c := range s2.Candidates {
		if containsCategory(c.Category) {
			candPairs = append(candPairs, fmt.Sprintf("%s:%.3f", c.Category, c.Confidence))
		}
	}
	if len(candPairs) == 0 {
		candPairs = []string{"General Information:0.500"}
	}
	stage2Out := "candidates=" + strings.Join(candPairs, ", ")

	// --- Stage 3: Choose Best Category ---
	var s3 stage3Choice
	p3 := promptChooseCategory(intentOut, s2)
	_ = geminiJSON(sys, p3, &s3)

	chosen := s3.Category
	if !containsCategory(chosen) {
		chosen = "General Information"
	}
	stage3Out := "chosen=" + chosen

	// --- Stage 4: Identify additional info needs (AI-driven) ---
	var s4 InfoNeeds
	p4 := promptIdentifyInfoNeeds(query, chosen)
	_ = geminiJSON(sys, p4, &s4)

	if s4.Original == "" {
		s4.Original = query
	}

	names := make([]string, 0, len(s4.RequiredInfo))
	for _, item := range s4.RequiredInfo {
		names = append(names, item.Name)
	}

	joinedNames := strings.Join(names, ", ")

	detailsJSON := fmt.Sprintf("additional information wanted: %s,", joinedNames)

	// --- Stage 5: Generate a short response (ask for required info explicitly) ---
	var s5 stage5Reply
	p5 := promptGenerateReply(chosen, s4)
	_ = geminiJSON(sys, p5, &s5)

	reply := s5.Reply
	if strings.TrimSpace(reply) == "" {
		reply = "Thanks for your message. Could you share a bit more detail so I can help?"
	}

	return []string{
		intentOut,
		stage2Out,
		stage3Out,
		detailsJSON,
		reply,
	}
}

// ===== Stage payloads =====

type stage1Intent struct {
	Intent string `json:"intent"`
}

type stage2Candidates struct {
	Candidates []struct {
		Category   string  `json:"category"`
		Confidence float64 `json:"confidence"` // 0..1
	} `json:"candidates"`
}

type stage3Choice struct {
	Category string `json:"category"` // one of allowed categories
}

type stage5Reply struct {
	Reply string `json:"reply"`
}

// ===== Details schema for stage 4 =====

type InfoItem struct {
	Name   string `json:"name"`
	Reason string `json:"reason,omitempty"`
}
type InfoNeeds struct {
	RequiredInfo []InfoItem `json:"additional_info"`
	Original     string     `json:"original_query"`
}

// ===== Prompts (instructions passed to Gemini) =====

func baseSystemPrompt() string {
	return fmt.Sprintf(
		`You are an assistant for a bank's customer support team. 
Your job is to analyze a customer's free-text message and help a non-AI system perform these five steps:

1) Interpret the customer's intent in one sentence.
2) Map the message to one or more POSSIBLE categories (with a confidence for each).
3) Choose the SINGLE best category from the allowed set.
4) Extract additional details (structured JSON).
5) Generate a short, helpful reply (1–3 short sentences) consistent with the chosen category.

ALLOWED CATEGORIES (use only these exact labels):
- %s

STRICT OUTPUT: When I ask for JSON, return ONLY valid JSON. 
Do NOT add explanations, markdown, or extra text.`,
		strings.Join(categories, "\n- "),
	)
}

func promptIntent(query string) string {
	return fmt.Sprintf(
		`TASK: Interpret the customer's intent in one sentence. 
Return JSON: {"intent": "<short sentence>"}.

Message:
%q`, query)
}

func promptMapCategories(query, priorIntent string) string {
	return fmt.Sprintf(
		`TASK: Suggest possible categories from the ALLOWED set, each with a confidence (0..1). 
Return JSON:
{
  "candidates": [
    {"category": "<one of allowed>", "confidence": <float 0..1>},
    ...
  ]
}
- Include 1–4 candidates total.
- If unsure, include "General Information" with a reasonable confidence.

ALLOWED:
%[1]s

PRIOR INTENT: %q
MESSAGE: %q`,
		strings.Join(categories, ", "),
		priorIntent,
		query,
	)
}

func promptChooseCategory(priorIntent string, cands stage2Candidates) string {
	// Flatten candidates to a compact JSON for context
	candsJSON := mustJSON(cands)
	return fmt.Sprintf(
		`TASK: Choose a SINGLE best category from ALLOWED based on the message and previous candidates. 
Return JSON: {"category":"<one of allowed>"}.

ALLOWED:
%[1]s

PRIOR INTENT: %q
CANDIDATES: %s`,
		strings.Join(categories, ", "),
		priorIntent,
		candsJSON,
	)
}

func promptIdentifyInfoNeeds(query, chosen string) string {
	return fmt.Sprintf(
		`TASK: From the customer's message and the chosen category, identify any additional information that would be needed to fully resolve the request.

Return STRICT JSON:
{
  "additional_info": [
    {"name": "<field name>", "reason": "<why it's needed>"}
  ],
  "original_query": %q
}

Guidance:
- Use concise, domain-appropriate names (e.g., "transaction_date", "amount", "currency", "card_type", "card_last4", "statement_period", "channel", "account_type", "loan_amount_range").
- Only include items a banker would reasonably request to proceed.
- If no facts can be inferred, return "known_facts": {}.
- provide a maximum of 5 additional info

CHOSEN CATEGORY: %q
MESSAGE: %q`, query, chosen, query)
}

func promptGenerateReply(chosen string, info InfoNeeds) string {
	ij := mustJSON(info)
	return fmt.Sprintf(
		`TASK: Write a concise, friendly reply (1–3 short sentences) to the customer.
- Acknowledge the request and the chosen category.
- Incorporate any KNOWN FACTS succinctly if helpful.
- Explicitly ask for the Additional items in one sentence that starts with:
  "To proceed, please share: <comma-separated additional_info names>."
- If there are zero additional_info items, confirm the next step you will take.

Return STRICT JSON: {"reply":"<message>"}.

CHOSEN CATEGORY: %q
INFO_NEEDS: %s`, chosen, ij)
}

// ===== Gemini REST (JSON-only helper) =====

type genPart struct {
	Text string `json:"text,omitempty"`
}
type genContent struct {
	Role  string    `json:"role,omitempty"`
	Parts []genPart `json:"parts,omitempty"`
}
type genReq struct {
	SystemInstruction *genContent       `json:"systemInstruction,omitempty"`
	Contents          []genContent      `json:"contents"`
	GenerationConfig  *generationConfig `json:"generationConfig,omitempty"`
}
type generationConfig struct {
	Temperature      float64  `json:"temperature,omitempty"`
	TopP             float64  `json:"topP,omitempty"`
	TopK             int      `json:"topK,omitempty"`
	ResponseMimeType string   `json:"response_mime_type,omitempty"`
	MaxOutputTokens  int      `json:"maxOutputTokens,omitempty"`
	CandidateCount   int      `json:"candidateCount,omitempty"`
	StopSequences    []string `json:"stopSequences,omitempty"`
	PresencePenalty  float64  `json:"presencePenalty,omitempty"`
	FrequencyPenalty float64  `json:"frequencyPenalty,omitempty"`
}

type genCandidate struct {
	Content genContent `json:"content"`
}
type genResp struct {
	Candidates []genCandidate `json:"candidates"`
}

// geminiJSON sends (system + user prompt) and unmarshals the FIRST candidate's text into out (JSON).
func geminiJSON(system, prompt string, out any) error {
	if apiKey == "" {
		return fmt.Errorf("missing API key: pass with -key")
	}
	if model == "" {
		model = "gemini-2.5-flash"
	}

	reqBody := genReq{
		SystemInstruction: &genContent{Parts: []genPart{{Text: system}}},
		Contents: []genContent{
			{Role: "user", Parts: []genPart{{Text: prompt}}},
		},
		GenerationConfig: &generationConfig{
			Temperature:      0.2,
			TopP:             0.95,
			TopK:             40,
			ResponseMimeType: "application/json",
			MaxOutputTokens:  1024,
		},
	}

	j, _ := json.Marshal(reqBody)
	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", model, apiKey)

	httpClient := &http.Client{Timeout: 30 * time.Second}
	req, _ := http.NewRequest(http.MethodPost, url, bytes.NewReader(j))
	req.Header.Set("Content-Type", "application/json")

	res, err := httpClient.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()

	if res.StatusCode/100 != 2 {
		b, _ := io.ReadAll(res.Body)
		return fmt.Errorf("gemini error: status=%d body=%s", res.StatusCode, string(b))
	}

	var gr genResp
	if err := json.NewDecoder(res.Body).Decode(&gr); err != nil {
		return err
	}
	if len(gr.Candidates) == 0 || len(gr.Candidates[0].Content.Parts) == 0 {
		return fmt.Errorf("no candidates returned")
	}

	// Gemini usually returns JSON in parts[0].text
	raw := gr.Candidates[0].Content.Parts[0].Text

	// If the model accidentally wrapped JSON in markdown, strip fences.
	raw = stripMarkdownJSON(raw)

	// Unmarshal into target
	if err := json.Unmarshal([]byte(raw), out); err != nil {
		// As a fallback, try to extract the first {...} block
		if js := firstJSONBlock(raw); js != "" {
			return json.Unmarshal([]byte(js), out)
		}
		return fmt.Errorf("failed to parse JSON: %v; raw=%s", err, raw)
	}
	return nil
}

// ===== Utilities =====

func containsCategory(s string) bool {
	for _, c := range categories {
		if strings.EqualFold(strings.TrimSpace(s), c) {
			return true
		}
	}
	return false
}

func mustJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func stripMarkdownJSON(s string) string {
	// remove ```json ... ``` fences if present
	s = strings.TrimSpace(s)
	re := regexp.MustCompile("(?s)^```(?:json)?\\s*(.*?)\\s*```$")
	if re.MatchString(s) {
		return re.ReplaceAllString(s, "$1")
	}
	return s
}

func firstJSONBlock(s string) string {
	re := regexp.MustCompile(`(?s)\{.*\}`)
	m := re.FindString(s)
	return strings.TrimSpace(m)
}

// ===== CLI =====

func main() {
	q := flag.String("q", "", "customer query (required)")
	k := flag.String("key", "", "Gemini API key (required)")
	m := flag.String("model", "gemini-2.5-flash", "Gemini model (default: gemini-2.5-flash)")
	flag.Parse()

	if strings.TrimSpace(*q) == "" || strings.TrimSpace(*k) == "" {
		fmt.Println(`usage:
  go run prompt-chain.go -key "<GEMINI_API_KEY>" -q "I was double charged $25 on 2025-10-01 on my credit card ending in 1234"
optional:
  -model "gemini-2.5-pro"`)
		return
	}
	apiKey = strings.TrimSpace(*k)
	model = strings.TrimSpace(*m)

	fmt.Printf("starting prompt chaining for query: %s \n", *q)

	steps := runPromptChain(*q)
	for i, s := range steps {
		fmt.Printf("Step %d: %s\n", i+1, s)
	}
}
