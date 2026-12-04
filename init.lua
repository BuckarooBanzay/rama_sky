-- Rama interior skybox. World axes: Rama's spin axis runs north-south (Z).
-- North (+Z): the hub bowl with the three stairways. South (-Z): Cylindrical Sea, Big Horn.
local textures = {
	"rama_sky_posy.png", -- Y+ top
	"rama_sky_negy.png", -- Y- bottom
	"rama_sky_posx.png", -- X+ east
	"rama_sky_negx.png", -- X- west
	"rama_sky_negz.png", -- Z- south
	"rama_sky_posz.png", -- Z+ north
}

core.register_on_joinplayer(function(player)
	player:set_sky({
		type = "skybox",
		base_color = "#b4bcc8",
		textures = textures,
		clouds = false,
	})
	player:set_sun({visible = false, sunrise_visible = false})
	player:set_moon({visible = false})
	player:set_stars({visible = false})
	player:override_day_night_ratio(1) -- the "suns" are always on
end)
