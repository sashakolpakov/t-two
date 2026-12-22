-- RST cannot nest inline math inside emphasis. Preserve theorem content.
function Div(d)
  if d.classes:includes("theorem") or d.classes:includes("lemma") then
    return d:walk({Emph = function(e) return e.content end})
  end
end
