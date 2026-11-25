-- Pandoc turns Markdown tables into `longtable`, which LaTeX refuses inside a two-column class such as IEEEtran
-- ("longtable not in 1-column mode"). For LaTeX output this filter rewrites every table as a `table*` float (spanning both
-- columns) with a plain `tabular`. Add the class `.single` to a table's caption attributes to get a one-column `table`.
-- Caption and label are kept, so Quarto's `@tbl-...` cross-references still resolve.

local function latex(blocks)
  local s = pandoc.write(pandoc.Pandoc(blocks), 'latex')
  return (s:gsub('%s+$', ''))
end

local function align_letter(a)
  if a == 'AlignRight' then return 'r' end
  if a == 'AlignCenter' then return 'c' end
  return 'l'
end

local function row_text(row)
  local cells = {}
  for _, c in ipairs(row.cells) do
    cells[#cells + 1] = latex(c.contents)
  end
  return table.concat(cells, ' & ') .. ' \\\\'
end

function Table(tbl)
  if not FORMAT:match('latex') then return nil end
  local n = #tbl.colspecs
  local spec = {}
  local single = tbl.classes:includes('single')
  for i, cs in ipairs(tbl.colspecs) do
    local w = cs[2]
    -- one-column tables use natural column widths (long raw cells such as \cite would otherwise force narrow p-columns)
    if not single and type(w) == 'number' and w > 0 then
      spec[i] = string.format('>{\\raggedright\\arraybackslash}p{(\\linewidth - %d\\tabcolsep) * \\real{%.4f}}', 2 * n, w)
    else
      spec[i] = align_letter(tostring(cs[1]))
    end
  end
  local env = single and 'table' or 'table*'
  local out = {}
  local id = tbl.identifier
  -- Quarto already wraps a cross-referenced one-column table in its own `table` float; nesting a second one fails.
  -- (After Quarto's cross-ref pass the id has moved to that float, so `.single` alone decides.)
  local wrap = not single
  if wrap then out[#out + 1] = '\\begin{' .. env .. '}' end
  out[#out + 1] = '\\centering\\footnotesize'
  local cap = latex(tbl.caption.long)
  if cap ~= '' and wrap then
    out[#out + 1] = '\\caption{' .. cap .. '}' .. ((id ~= nil and id ~= '') and ('\\label{' .. id .. '}') or '')
  end
  out[#out + 1] = '\\begin{tabular}{' .. table.concat(spec, ' ') .. '}'
  out[#out + 1] = '\\toprule'
  for _, r in ipairs(tbl.head.rows) do out[#out + 1] = row_text(r) end
  out[#out + 1] = '\\midrule'
  for _, b in ipairs(tbl.bodies) do
    for _, r in ipairs(b.body) do out[#out + 1] = row_text(r) end
  end
  out[#out + 1] = '\\bottomrule'
  out[#out + 1] = '\\end{tabular}'
  if wrap then out[#out + 1] = '\\end{' .. env .. '}' end
  return pandoc.RawBlock('latex', table.concat(out, '\n'))
end
