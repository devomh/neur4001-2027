--[[
brain-explorer.lua: the course's 3D brain (NEUR4001/_design/overlay.md, "Lesson devices" 1).

  ::: {#brain-l06 .brain-explorer regions="fusiform:network amygdala:debated" side=right view=below}
  ![What the picture shows.](figures/l06_brain.png)       <- the still image: seen before the model loads

  A description of the view in words.                     <- always on the page
  :::

regions: names from assets/brain/atlas.json, a structure (`SN`), a composite (`hippocampus`) or a pathway
         (`arcuate`), each with an optional role: damaged, network, debated.
side:    both (default), left or right.   view: left (default), right, front, back, above, below.
zoom: 1 (default) and up; over 1 also centers the view on the named regions.
explode, others: 0 to 100, the sliders' starting values.   labels=no, quiz=no.
A name that the atlas does not have stops the render.
]]
local built = 0
local ROLES = { damaged = true, network = true, debated = true }
local VIEWS = { left = true, right = true, front = true, back = true, above = true, below = true }
local SIDES = { both = true, left = true, right = true }

local function read(name)
  local f = assert(io.open(quarto.utils.resolve_path(name), "r"), "brain-explorer: cannot read " .. name)
  local s = f:read("a")
  f:close()
  return s
end

local known
local function check(regions)
  if not known then
    known = {}
    local atlas = pandoc.json.decode(read("brain/atlas.json"), false)
    for _, key in ipairs({ "structures", "composites", "pathways" }) do
      for _, s in ipairs(atlas[key]) do known[s.id] = true end
    end
  end
  local n = 0
  for item in regions:gmatch("%S+") do
    n = n + 1
    local id, role = item:match("^([^:]+):(.+)$")
    id = id or item
    if not known[id] then error("brain-explorer: no region '" .. id .. "' in the atlas") end
    if role and not ROLES[role] then error("brain-explorer: unknown role '" .. role .. "'") end
  end
  if n == 0 then error("brain-explorer: regions= is empty") end
end

local function Div(div)
  if not div.classes:includes("brain-explorer") then return nil end
  if not quarto.doc.is_format("html") then return nil end
  local a = div.attributes
  check(a.regions or "")
  if not VIEWS[a.view or "left"] then error("brain-explorer: unknown view '" .. a.view .. "'") end
  if not SIDES[a.side or "both"] then error("brain-explorer: unknown side '" .. a.side .. "'") end
  if a.zoom and not (tonumber(a.zoom) and tonumber(a.zoom) >= 0.5) then error("brain-explorer: zoom= is a number from 0.5 up") end
  if #div.content < 2 then error("brain-explorer: give the still image and a description in words") end
  built = built + 1
  a.assets = (quarto.project.offset or ".") .. "/assets/brain/"
  local still = pandoc.Div({ div.content[1] }, pandoc.Attr("", { "brain-still" }))
  local words = pandoc.Div({ table.unpack(div.content, 2) }, pandoc.Attr("", { "brain-words" }))
  local stage = pandoc.RawBlock("html",
    '<div class="brain-stage" hidden></div>\n<p class="brain-open"><button type="button">Open the 3D model</button></p>')
  div.content = { still, stage, words }
  return div
end

local function finish()
  if built > 0 then
    quarto.doc.include_text("in-header", "<style>\n" .. read("brain-explorer.css") .. "</style>")
    quarto.doc.include_text("after-body", "<script>\n" .. read("brain-explorer.js") .. "</script>")
  end
end

return { { Div = Div }, { Pandoc = finish } }
