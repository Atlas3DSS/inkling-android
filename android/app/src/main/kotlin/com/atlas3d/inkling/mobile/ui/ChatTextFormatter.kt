package com.atlas3d.inkling.mobile.ui

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight

/**
 * Lightweight, zero-dependency Markdown + LaTeX math formatter for on-device streaming chat.
 * Converts common LaTeX expressions (`$p_1, p_2, \dots, p_n$`, `$$N = (p_1 \cdot p_2) + 1$$`,
 * `\sqrt{2}`, `\frac{a}{b}`, `\blacksquare`) into clean Unicode typography and renders
 * Markdown `**bold**`, `*italic*`, `` `code` ``, and headings into Compose [AnnotatedString]
 * without WebView overhead.
 */
object ChatTextFormatter {

    private val latexSymbols: List<Pair<String, String>> = listOf(
        "\\blacksquare" to "∎",
        "\\square" to "□",
        "\\qed" to "∎",
        "\\cdots" to "⋯",
        "\\ldots" to "…",
        "\\dots" to "…",
        "\\cdot" to "·",
        "\\times" to "×",
        "\\div" to "÷",
        "\\pm" to "±",
        "\\mp" to "∓",
        "\\leq" to "≤",
        "\\le" to "≤",
        "\\geq" to "≥",
        "\\ge" to "≥",
        "\\neq" to "≠",
        "\\ne" to "≠",
        "\\approx" to "≈",
        "\\equiv" to "≡",
        "\\infty" to "∞",
        "\\Rightarrow" to "⇒",
        "\\implies" to "⇒",
        "\\Leftrightarrow" to "⇔",
        "\\iff" to "⇔",
        "\\rightarrow" to "→",
        "\\to" to "→",
        "\\leftarrow" to "←",
        "\\forall" to "∀",
        "\\exists" to "∃",
        "\\notin" to "∉",
        "\\in" to "∈",
        "\\subseteq" to "⊆",
        "\\subset" to "⊂",
        "\\cup" to "∪",
        "\\cap" to "∩",
        "\\emptyset" to "∅",
        "\\sum" to "∑",
        "\\prod" to "∏",
        "\\int" to "∫",
        "\\partial" to "∂",
        "\\nabla" to "∇",
        "\\alpha" to "α",
        "\\beta" to "β",
        "\\gamma" to "γ",
        "\\Gamma" to "Γ",
        "\\delta" to "δ",
        "\\Delta" to "Δ",
        "\\varepsilon" to "ε",
        "\\epsilon" to "ε",
        "\\zeta" to "ζ",
        "\\eta" to "η",
        "\\theta" to "θ",
        "\\Theta" to "Θ",
        "\\kappa" to "κ",
        "\\lambda" to "λ",
        "\\Lambda" to "Λ",
        "\\mu" to "μ",
        "\\nu" to "ν",
        "\\xi" to "ξ",
        "\\Xi" to "Ξ",
        "\\pi" to "π",
        "\\Pi" to "Π",
        "\\rho" to "ρ",
        "\\sigma" to "σ",
        "\\Sigma" to "Σ",
        "\\tau" to "τ",
        "\\varphi" to "φ",
        "\\phi" to "φ",
        "\\Phi" to "Φ",
        "\\chi" to "χ",
        "\\psi" to "ψ",
        "\\Psi" to "Ψ",
        "\\omega" to "ω",
        "\\Omega" to "Ω",
        "\\hbar" to "ℏ",
        "\\ell" to "ℓ",
        "\\propto" to "∝",
        "\\sim" to "∼",
        "\\dagger" to "†",
        "\\otimes" to "⊗",
        "\\oplus" to "⊕",
        "\\mathbb{N}" to "ℕ",
        "\\mathbb{Z}" to "ℤ",
        "\\mathbb{Q}" to "ℚ",
        "\\mathbb{R}" to "ℝ",
        "\\mathbb{C}" to "ℂ",
        "\\left" to "",
        "\\right" to "",
        "\\qquad" to "   ",
        "\\quad" to "  ",
        "\\," to " ",
        "\\;" to " ",
        "\\!" to "",
    )

    private val subscriptMap = mapOf(
        '0' to '₀', '1' to '₁', '2' to '₂', '3' to '₃', '4' to '₄',
        '5' to '₅', '6' to '₆', '7' to '₇', '8' to '₈', '9' to '₉',
        '+' to '₊', '-' to '₋', '=' to '₌', '(' to '₍', ')' to '₎',
        'a' to 'ₐ', 'e' to 'ₑ', 'h' to 'ₕ', 'i' to 'ᵢ', 'j' to 'ⱼ',
        'k' to 'ₖ', 'l' to 'ₗ', 'm' to 'ₘ', 'n' to 'ₙ', 'o' to 'ₒ',
        'p' to 'ₚ', 'r' to 'ᵣ', 's' to 'ₛ', 't' to 'ₜ', 'u' to 'ᵤ',
        'v' to 'ᵥ', 'x' to 'ₓ',
    )

    private val superscriptMap = mapOf(
        '0' to '⁰', '1' to '¹', '2' to '²', '3' to '³', '4' to '⁴',
        '5' to '⁵', '6' to '⁶', '7' to '⁷', '8' to '⁸', '9' to '⁹',
        '+' to '⁺', '-' to '⁻', '=' to '⁼', '(' to '⁽', ')' to '⁾',
        'n' to 'ⁿ', 'i' to 'ⁱ',
    )

    private val blockMathRegex = Regex("""\$\$([\s\S]+?)\$\$""")
    private val inlineMathRegex = Regex("""(?<!\$)\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)""")
    private val bracketBlockMathRegex = Regex("""\\\[([\s\S]+?)\\\]""")
    private val parenInlineMathRegex = Regex("""\\\((.+?)\\\)""")
    private val sqrtRegex = Regex("""\\sqrt\{([^{}]+)\}""")
    private val fracRegex = Regex("""\\frac\{([^{}]+)\}\{([^{}]+)\}""")
    private val textCmdRegex = Regex("""\\(?:text|mathrm|mathbf|boldsymbol|mathcal|mathit|operatorname|vec|hat|bar|tilde)\{([^{}]+)\}""")
    private val bareFontCmdRegex = Regex("""\\(?:mathbf|mathrm|boldsymbol|mathcal|vec|hat|bar)\s+([A-Za-z0-9])""")
    private val unclosedBracketBlockRegex = Regex("""\\\[([\s\S]+)$""")
    private val bracedSubRegex = Regex("""_\{([^{}]+)\}""")
    private val singleSubRegex = Regex("""_([0-9a-z])""")
    private val bracedSupRegex = Regex("""\^\{([^{}]+)\}""")
    private val singleSupRegex = Regex("""\^([0-9ni])""")

    private fun toSubscript(s: String): String =
        if (s.all { it in subscriptMap }) s.map { subscriptMap[it]!! }.joinToString("") else "_$s"

    private fun toSuperscript(s: String): String =
        if (s.all { it in superscriptMap }) s.map { superscriptMap[it]!! }.joinToString("") else "^$s"

    internal fun formatLatexBody(expr: String): String {
        var s = expr.trim()
        s = textCmdRegex.replace(s) { it.groupValues[1] }
        s = bareFontCmdRegex.replace(s) { it.groupValues[1] }
        s = fracRegex.replace(s) { m ->
            val num = m.groupValues[1].trim()
            val den = m.groupValues[2].trim()
            val nPart = if (num.length <= 2 && !num.contains(' ')) num else "($num)"
            val dPart = if (den.length <= 2 && !den.contains(' ')) den else "($den)"
            "$nPart/$dPart"
        }
        s = sqrtRegex.replace(s) { m ->
            val inner = m.groupValues[1].trim()
            if (inner.length <= 2 && !inner.contains(' ')) "√$inner" else "√($inner)"
        }
        for ((cmd, sym) in latexSymbols) {
            if (s.contains(cmd)) {
                s = s.replace(cmd, sym)
            }
        }
        s = textCmdRegex.replace(s) { it.groupValues[1] }
        s = bareFontCmdRegex.replace(s) { it.groupValues[1] }
        s = bracedSubRegex.replace(s) { toSubscript(it.groupValues[1].trim()) }
        s = singleSubRegex.replace(s) { toSubscript(it.groupValues[1]) }
        s = bracedSupRegex.replace(s) { toSuperscript(it.groupValues[1].trim()) }
        s = singleSupRegex.replace(s) { toSuperscript(it.groupValues[1]) }
        return s.replace(Regex(" {2,}"), " ").trim()
    }

    /**
     * Converts LaTeX math spans (`$$...$$`, `$...$`, `\[...\]`, `\(...\)`) to clean Unicode math
     * while preserving normal currency like "$50 and $100".
     */
    fun normalizeMathAndLatex(raw: String): String {
        if (!raw.contains('$') && !raw.contains('\\')) return raw
        var out = blockMathRegex.replace(raw) { m -> formatLatexBody(m.groupValues[1]) }
        out = bracketBlockMathRegex.replace(out) { m -> formatLatexBody(m.groupValues[1]) }
        out = parenInlineMathRegex.replace(out) { m -> formatLatexBody(m.groupValues[1]) }
        out = unclosedBracketBlockRegex.replace(out) { m -> formatLatexBody(m.groupValues[1]) }
        out = inlineMathRegex.replace(out) { m ->
            val body = m.groupValues[1]
            // Avoid rewriting currency spans like "$50 and $100"
            val looksCurrency = body.firstOrNull()?.isDigit() == true &&
                body.contains(' ') &&
                !body.contains('\\') &&
                !body.contains('=') &&
                !body.contains('+') &&
                !body.contains('^') &&
                !body.contains('_')
            if (looksCurrency) m.value else formatLatexBody(body)
        }
        return out
    }

    /**
     * Produces a Compose [AnnotatedString] with clean math typography plus Markdown headings,
     * `**bold**`, `*italic*`, and `` `inline code` `` spans.
     */
    fun formatRichText(
        raw: String,
        codeBackground: Color = Color(0xFFE9F0F2),
    ): AnnotatedString {
        val text = normalizeMathAndLatex(raw)
        return buildAnnotatedString {
            val lines = text.split('\n')
            lines.forEachIndexed { lineIdx, rawLine ->
                if (lineIdx > 0) append('\n')
                val headingMatch = Regex("""^(#{1,4})\s+(.+)$""").matchEntire(rawLine)
                if (headingMatch != null) {
                    val start = length
                    appendInlineMarkdown(headingMatch.groupValues[2], codeBackground)
                    addStyle(SpanStyle(fontWeight = FontWeight.Bold), start, length)
                } else {
                    appendInlineMarkdown(rawLine, codeBackground)
                }
            }
        }
    }

    private fun AnnotatedString.Builder.appendInlineMarkdown(line: String, codeBg: Color) {
        var i = 0
        val n = line.length
        while (i < n) {
            // Bold: **text**
            if (i + 1 < n && line[i] == '*' && line[i + 1] == '*') {
                val end = line.indexOf("**", i + 2)
                if (end > i + 2) {
                    val start = length
                    append(line.substring(i + 2, end))
                    addStyle(SpanStyle(fontWeight = FontWeight.Bold), start, length)
                    i = end + 2
                    continue
                }
            }
            // Inline code: `code`
            if (line[i] == '`') {
                val end = line.indexOf('`', i + 1)
                if (end > i + 1) {
                    val start = length
                    append(line.substring(i + 1, end))
                    addStyle(
                        SpanStyle(
                            fontFamily = FontFamily.Monospace,
                            background = codeBg,
                        ),
                        start,
                        length,
                    )
                    i = end + 1
                    continue
                }
            }
            // Italic: *text* (not list bullet "* ")
            if (line[i] == '*' && i + 1 < n && !line[i + 1].isWhitespace()) {
                val end = line.indexOf('*', i + 1)
                if (end > i + 1 && !line[end - 1].isWhitespace()) {
                    val start = length
                    append(line.substring(i + 1, end))
                    addStyle(SpanStyle(fontStyle = FontStyle.Italic), start, length)
                    i = end + 1
                    continue
                }
            }
            append(line[i])
            i++
        }
    }
}
